"""
Consolidated Multi-Object Tracking Module (ByteTrack + Kalman Filter + Matching).

Merged from:
- kalman_filter.py: 8-D Kalman Filter and bounding box format conversions
- matching.py: IoU/embedding cost matrices, score/motion fusion, Hungarian assignment
- byte_tracker.py: TrackState, STrack, track pool utilities, and BYTETracker
"""

from typing import Any, List, Optional, Tuple, Union

import numpy as np
import scipy.linalg
from scipy.optimize import linear_sum_assignment


__all__ = [
    "CHI2INV95",
    "tlwh_to_xyah",
    "tlbr_to_xyah",
    "xyah_to_tlwh",
    "xyah_to_tlbr",
    "KalmanFilter",
    "bbox_ious",
    "iou_distance",
    "embedding_distance",
    "linear_assignment",
    "fuse_score",
    "fuse_motion",
    "TrackState",
    "STrack",
    "joint_stracks",
    "sub_stracks",
    "remove_duplicate_stracks",
    "BYTETracker",
]


# =============================================================================
# 1. Kalman Filter & Bounding Box Coordinate Utilities
# =============================================================================

# 0.95 quantile of Chi-square distribution for gating
# Keys: degrees of freedom
CHI2INV95 = {
    1: 3.8415,
    2: 5.9915,
    3: 7.8147,
    4: 9.4877,
    5: 11.070,
    6: 12.592,
    7: 14.067,
    8: 15.507,
    9: 16.919,
}


def tlwh_to_xyah(tlwh: Union[np.ndarray, list, tuple]) -> np.ndarray:
    """
    Convert bounding box format [top_left_x, top_left_y, width, height]
    to [center_x, center_y, aspect_ratio, height], where aspect_ratio = width / height.

    Args:
        tlwh: Array-like bounding box [x, y, w, h].

    Returns:
        np.ndarray: [cx, cy, a, h].
    """
    tlwh = np.asarray(tlwh, dtype=float)
    ret = tlwh.copy()
    ret[0] = tlwh[0] + tlwh[2] / 2.0  # cx = x + w / 2
    ret[1] = tlwh[1] + tlwh[3] / 2.0  # cy = y + h / 2
    ret[2] = tlwh[2] / max(tlwh[3], 1e-6)  # a = w / h
    ret[3] = tlwh[3]  # h
    return ret


def tlbr_to_xyah(tlbr: Union[np.ndarray, list, tuple]) -> np.ndarray:
    """
    Convert bounding box format [x1, y1, x2, y2]
    to [center_x, center_y, aspect_ratio, height].

    Args:
        tlbr: Array-like bounding box [x1, y1, x2, y2].

    Returns:
        np.ndarray: [cx, cy, a, h].
    """
    tlbr = np.asarray(tlbr, dtype=float)
    w = max(tlbr[2] - tlbr[0], 0.0)
    h = max(tlbr[3] - tlbr[1], 1e-6)
    cx = tlbr[0] + w / 2.0
    cy = tlbr[1] + h / 2.0
    a = w / h
    return np.array([cx, cy, a, h], dtype=float)


def xyah_to_tlwh(xyah: Union[np.ndarray, list, tuple]) -> np.ndarray:
    """
    Convert bounding box format [center_x, center_y, aspect_ratio, height]
    to [top_left_x, top_left_y, width, height].

    Args:
        xyah: Array-like [cx, cy, a, h].

    Returns:
        np.ndarray: [x, y, w, h].
    """
    xyah = np.asarray(xyah, dtype=float)
    ret = xyah.copy()
    w = ret[2] * ret[3]
    h = ret[3]
    ret[0] = ret[0] - w / 2.0  # x = cx - w / 2
    ret[1] = ret[1] - h / 2.0  # y = cy - h / 2
    ret[2] = w
    ret[3] = h
    return ret


def xyah_to_tlbr(xyah: Union[np.ndarray, list, tuple]) -> np.ndarray:
    """
    Convert bounding box format [center_x, center_y, aspect_ratio, height]
    to [x1, y1, x2, y2].

    Args:
        xyah: Array-like [cx, cy, a, h].

    Returns:
        np.ndarray: [x1, y1, x2, y2].
    """
    tlwh = xyah_to_tlwh(xyah)
    tlwh[2] += tlwh[0]  # x2 = x1 + w
    tlwh[3] += tlwh[1]  # y2 = y1 + h
    return tlwh


class KalmanFilter:
    """
    A Kalman filter for tracking bounding boxes in image space.

    The 8-dimensional state space:
        [cx, cy, a, h, vx, vy, va, vh]
    contains the bounding box center position (cx, cy), aspect ratio a = w / h,
    height h, and their respective velocities.

    The 4-dimensional observation space:
        [cx, cy, a, h]
    is taken as direct observation of the state space.
    """

    def __init__(self) -> None:
        """Initialize the Kalman filter motion and update matrices."""
        ndim = 4
        dt = 1.0

        # State transition matrix F (8x8)
        # [I_4  dt*I_4]
        # [0_4    I_4 ]
        self._motion_mat = np.eye(2 * ndim, 2 * ndim, dtype=float)
        for i in range(ndim):
            self._motion_mat[i, ndim + i] = dt

        # Measurement projection matrix H (4x8)
        # [I_4  0_4]
        self._update_mat = np.eye(ndim, 2 * ndim, dtype=float)

        # Process / measurement noise scale factors
        self._std_weight_position = 1.0 / 20.0
        self._std_weight_velocity = 1.0 / 160.0

    def initiate(self, measurement: Union[np.ndarray, list, tuple]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create a new track from an unassociated measurement [cx, cy, a, h].

        Args:
            measurement: Bounding box coordinates [cx, cy, a, h].

        Returns:
            Tuple[np.ndarray, np.ndarray]:
                mean: Initial state vector (8,)
                covariance: Initial covariance matrix (8, 8)
        """
        meas = np.asarray(measurement, dtype=float)
        mean_pos = meas[:4]
        mean_vel = np.zeros_like(mean_pos)
        mean = np.r_[mean_pos, mean_vel]

        h = meas[3]
        std = [
            2.0 * self._std_weight_position * h,
            2.0 * self._std_weight_position * h,
            1e-2,
            2.0 * self._std_weight_position * h,
            10.0 * self._std_weight_velocity * h,
            10.0 * self._std_weight_velocity * h,
            1e-5,
            10.0 * self._std_weight_velocity * h,
        ]
        covariance = np.diag(np.square(std))
        return mean, covariance

    def predict(self, mean: np.ndarray, covariance: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run Kalman filter prediction step.

        Computes prior distribution at time k given posterior at time k-1:
            mean = F * mean
            cov = F * cov * F^T + Q

        Args:
            mean: State mean vector at time k-1 (8,).
            covariance: State covariance matrix at time k-1 (8, 8).

        Returns:
            Tuple[np.ndarray, np.ndarray]:
                mean: Predicted state mean vector (8,)
                covariance: Predicted state covariance matrix (8, 8)
        """
        h = mean[3]
        std_pos = [
            self._std_weight_position * h,
            self._std_weight_position * h,
            1e-2,
            self._std_weight_position * h,
        ]
        std_vel = [
            self._std_weight_velocity * h,
            self._std_weight_velocity * h,
            1e-5,
            self._std_weight_velocity * h,
        ]
        motion_cov = np.diag(np.square(np.r_[std_pos, std_vel]))

        mean = np.dot(self._motion_mat, mean)
        covariance = (
            np.linalg.multi_dot((self._motion_mat, covariance, self._motion_mat.T))
            + motion_cov
        )
        return mean, covariance

    def project(self, mean: np.ndarray, covariance: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Project state distribution to measurement space:
            projected_mean = H * mean
            projected_cov = H * covariance * H^T + R

        Args:
            mean: State mean vector (8,).
            covariance: State covariance matrix (8, 8).

        Returns:
            Tuple[np.ndarray, np.ndarray]:
                projected_mean: Projected measurement mean (4,)
                projected_cov: Projected innovation covariance (4, 4)
        """
        h = mean[3]
        std = [
            self._std_weight_position * h,
            self._std_weight_position * h,
            1e-1,
            self._std_weight_position * h,
        ]
        innovation_cov = np.diag(np.square(std))

        projected_mean = np.dot(self._update_mat, mean)
        projected_cov = (
            np.linalg.multi_dot((self._update_mat, covariance, self._update_mat.T))
            + innovation_cov
        )
        return projected_mean, projected_cov

    def update(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        measurement: Union[np.ndarray, list, tuple],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run Kalman filter correction/update step.

        Args:
            mean: Predicted state mean vector (8,).
            covariance: Predicted state covariance matrix (8, 8).
            measurement: Measurement vector [cx, cy, a, h] (4,).

        Returns:
            Tuple[np.ndarray, np.ndarray]:
                new_mean: Corrected state mean vector (8,)
                new_covariance: Corrected state covariance matrix (8, 8)
        """
        measurement = np.asarray(measurement, dtype=float)
        projected_mean, projected_cov = self.project(mean, covariance)

        # Solve for Kalman gain K = covariance * H^T * inv(projected_cov)
        # Using numerically stable Cholesky factorization of projected_cov
        chol_factor, lower = scipy.linalg.cho_factor(
            projected_cov, lower=True, check_finite=False
        )
        kalman_gain = scipy.linalg.cho_solve(
            (chol_factor, lower),
            np.dot(covariance, self._update_mat.T).T,
            check_finite=False,
        ).T

        innovation = measurement - projected_mean
        new_mean = mean + np.dot(kalman_gain, innovation)
        new_covariance = covariance - np.linalg.multi_dot(
            (kalman_gain, projected_cov, kalman_gain.T)
        )
        return new_mean, new_covariance

    def gating_distance(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        measurements: np.ndarray,
        only_position: bool = False,
    ) -> np.ndarray:
        """
        Compute squared Mahalanobis distance between state distribution and measurements.

        A suitable distance threshold can be obtained from the Chi-square distribution
        (e.g., 9.4877 for 4-DOF or 5.9915 for 2-DOF at 95% confidence).

        Args:
            mean: State mean vector (8,).
            covariance: State covariance matrix (8, 8).
            measurements: An (N, 4) or (N, 2) array of N measurements.
            only_position: If True, only compute distance on [cx, cy] (2-DOF).
                           If False, compute on [cx, cy, a, h] (4-DOF).

        Returns:
            np.ndarray: Array of shape (N,) containing squared Mahalanobis distances.
        """
        projected_mean, projected_cov = self.project(mean, covariance)

        if only_position:
            projected_mean = projected_mean[:2]
            projected_cov = projected_cov[:2, :2]
            meas = np.asarray(measurements, dtype=float)[:, :2]
        else:
            meas = np.asarray(measurements, dtype=float)[:, :4]

        diff = meas - projected_mean

        # d^2 = diff * inv(cov) * diff^T
        # Solved efficiently using Cholesky factor L: cov = L * L^T
        try:
            cholesky_factor = np.linalg.cholesky(projected_cov)
            z = scipy.linalg.solve_triangular(
                cholesky_factor,
                diff.T,
                lower=True,
                check_finite=False,
                overwrite_b=False,
            )
            squared_maha = np.sum(z * z, axis=0)
        except np.linalg.LinAlgError:
            # Fallback if covariance matrix is not strictly positive definite
            inv_cov = np.linalg.pinv(projected_cov)
            squared_maha = np.sum(np.dot(diff, inv_cov) * diff, axis=1)

        return squared_maha


# =============================================================================
# 2. Matching and Association Utilities
# =============================================================================


def bbox_ious(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """
    Compute pairwise Intersection-over-Union (IoU) between two sets of bounding boxes.

    Boxes are in format [x1, y1, x2, y2] (top-left, bottom-right).

    Args:
        boxes_a: Array of shape (N, 4).
        boxes_b: Array of shape (M, 4).

    Returns:
        np.ndarray: IoU matrix of shape (N, M).
    """
    n = len(boxes_a)
    m = len(boxes_b)
    if n == 0 or m == 0:
        return np.zeros((n, m), dtype=float)

    boxes_a = np.ascontiguousarray(boxes_a, dtype=float)
    boxes_b = np.ascontiguousarray(boxes_b, dtype=float)

    # Intersection coordinates
    # boxes_a: (N, 1, 4), boxes_b: (1, M, 4)
    x1 = np.maximum(boxes_a[:, 0:1], boxes_b[:, 0])
    y1 = np.maximum(boxes_a[:, 1:2], boxes_b[:, 1])
    x2 = np.minimum(boxes_a[:, 2:3], boxes_b[:, 2])
    y2 = np.minimum(boxes_a[:, 3:4], boxes_b[:, 3])

    w = np.maximum(0.0, x2 - x1)
    h = np.maximum(0.0, y2 - y1)
    intersection = w * h

    area_a = np.maximum(0.0, (boxes_a[:, 2] - boxes_a[:, 0])) * np.maximum(
        0.0, (boxes_a[:, 3] - boxes_a[:, 1])
    )
    area_b = np.maximum(0.0, (boxes_b[:, 2] - boxes_b[:, 0])) * np.maximum(
        0.0, (boxes_b[:, 3] - boxes_b[:, 1])
    )
    union = np.expand_dims(area_a, 1) + np.expand_dims(area_b, 0) - intersection

    ious = np.zeros((n, m), dtype=float)
    valid = union > 0.0
    ious[valid] = intersection[valid] / union[valid]
    return ious


def _extract_tlbrs(items: Any) -> np.ndarray:
    """
    Helper to extract bounding boxes in [x1, y1, x2, y2] format
    from STrack instances, numpy arrays, or coordinate sequences.

    Args:
        items: List of STrack objects, numpy array, or list of boxes.

    Returns:
        np.ndarray: Array of shape (N, 4).
    """
    if items is None or len(items) == 0:
        return np.empty((0, 4), dtype=float)

    if isinstance(items, np.ndarray):
        if items.ndim == 1:
            items = items[np.newaxis, :]
        return items[:, :4].astype(float)

    tlbrs = []
    for item in items:
        if hasattr(item, "tlbr"):
            tlbrs.append(item.tlbr)
        elif hasattr(item, "tlwh"):
            tlwh = item.tlwh
            tlbrs.append([tlwh[0], tlwh[1], tlwh[0] + tlwh[2], tlwh[1] + tlwh[3]])
        elif isinstance(item, (list, tuple, np.ndarray)):
            tlbrs.append(item[:4])
        else:
            raise TypeError(f"Cannot extract bounding box from object: {type(item)}")

    return np.asarray(tlbrs, dtype=float)


def iou_distance(tracks: Any, detections: Any) -> np.ndarray:
    """
    Compute pairwise cost matrix between tracks and detections based on 1 - IoU.

    Args:
        tracks: List of STrack objects or (N, 4) array.
        detections: List of STrack objects or (M, 4) / (M, 6) array.

    Returns:
        np.ndarray: Cost matrix of shape (N, M), where cost = 1.0 - IoU.
    """
    boxes_a = _extract_tlbrs(tracks)
    boxes_b = _extract_tlbrs(detections)

    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.empty((len(boxes_a), len(boxes_b)), dtype=float)

    ious = bbox_ious(boxes_a, boxes_b)
    cost_matrix = 1.0 - ious
    return cost_matrix


def embedding_distance(
    tracks: Any, detections: Any, metric: str = "cosine"
) -> np.ndarray:
    """
    Compute pairwise distance matrix based on appearance embeddings.

    Args:
        tracks: List of tracks containing features (e.g. track.smooth_feat or track.curr_feat).
        detections: List of detections containing features (e.g. det.curr_feat).
        metric: Distance metric ('cosine' supported).

    Returns:
        np.ndarray: Cost matrix of shape (len(tracks), len(detections)).
    """
    n = len(tracks) if tracks is not None else 0
    m = len(detections) if detections is not None else 0

    if n == 0 or m == 0:
        return np.empty((n, m), dtype=float)

    # Extract feature vectors
    track_feats = []
    for t in tracks:
        feat = getattr(t, "smooth_feat", None)
        if feat is None:
            feat = getattr(t, "curr_feat", None)
        if feat is None and hasattr(t, "features") and len(t.features) > 0:
            feat = t.features[-1]
        track_feats.append(feat)

    det_feats = []
    for d in detections:
        feat = getattr(d, "curr_feat", None)
        if feat is None and hasattr(d, "features") and len(d.features) > 0:
            feat = d.features[-1]
        det_feats.append(feat)

    # Check if features are available
    if any(f is None for f in track_feats) or any(f is None for f in det_feats):
        # Fall back to default distance of 1.0 if embeddings are missing
        return np.ones((n, m), dtype=float)

    feats_a = np.asarray(track_feats, dtype=float)
    feats_b = np.asarray(det_feats, dtype=float)

    if metric == "cosine":
        # Normalize features
        norm_a = np.linalg.norm(feats_a, axis=1, keepdims=True)
        norm_b = np.linalg.norm(feats_b, axis=1, keepdims=True)
        feats_a = feats_a / np.maximum(norm_a, 1e-12)
        feats_b = feats_b / np.maximum(norm_b, 1e-12)

        # Cosine similarity S = A @ B^T -> Cosine distance = 1 - S
        cosine_sim = np.dot(feats_a, feats_b.T)
        cost_matrix = np.maximum(0.0, 1.0 - cosine_sim)
        return cost_matrix
    else:
        raise ValueError(f"Unsupported metric: {metric}")


def linear_assignment(
    cost_matrix: np.ndarray, thresh: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Solve linear assignment problem using the Hungarian algorithm
    (scipy.optimize.linear_sum_assignment).

    Matches with cost > thresh are rejected and added to unmatched pools.

    Args:
        cost_matrix: Cost matrix of shape (N, M).
        thresh: Maximum allowed cost threshold for a valid match.

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray]:
            matches: Array of shape (K, 2) containing paired (track_idx, det_idx).
            unmatched_tracks: Array of unmatched track indices.
            unmatched_detections: Array of unmatched detection indices.
    """
    if cost_matrix.size == 0:
        return (
            np.empty((0, 2), dtype=int),
            np.arange(cost_matrix.shape[0], dtype=int),
            np.arange(cost_matrix.shape[1], dtype=int),
        )

    # Replace NaNs or Infs if any
    cost_matrix = np.nan_to_num(cost_matrix, nan=1e5, posinf=1e5, neginf=-1e5)

    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    matches = []
    unmatched_tracks = []
    unmatched_detections = []

    for r, c in zip(row_ind, col_ind):
        if cost_matrix[r, c] > thresh:
            unmatched_tracks.append(r)
            unmatched_detections.append(c)
        else:
            matches.append((r, c))

    # Identify tracks and detections that were not assigned at all by linear_sum_assignment
    assigned_rows = set(row_ind)
    for r in range(cost_matrix.shape[0]):
        if r not in assigned_rows:
            unmatched_tracks.append(r)

    assigned_cols = set(col_ind)
    for c in range(cost_matrix.shape[1]):
        if c not in assigned_cols:
            unmatched_detections.append(c)

    matches_arr = (
        np.asarray(matches, dtype=int)
        if len(matches) > 0
        else np.empty((0, 2), dtype=int)
    )
    unmatched_tracks_arr = np.asarray(unmatched_tracks, dtype=int)
    unmatched_detections_arr = np.asarray(unmatched_detections, dtype=int)

    return matches_arr, unmatched_tracks_arr, unmatched_detections_arr


def fuse_score(cost_matrix: np.ndarray, detections: Any) -> np.ndarray:
    """
    Fuse IoU cost with detection confidence scores.

    Formula:
        iou_sim = 1.0 - cost_matrix
        fuse_sim = iou_sim * score
        fuse_cost = 1.0 - fuse_sim

    Higher detection score lowers the assignment cost for high-IoU candidates.

    Args:
        cost_matrix: Cost matrix of shape (N, M).
        detections: List of detections or array of detections with score at index 4.

    Returns:
        np.ndarray: Score-fused cost matrix of shape (N, M).
    """
    if cost_matrix.size == 0:
        return cost_matrix.copy()

    iou_sim = 1.0 - cost_matrix

    if hasattr(detections[0], "score"):
        det_scores = np.array([det.score for det in detections], dtype=float)
    elif isinstance(detections, np.ndarray) and detections.shape[1] > 4:
        det_scores = detections[:, 4].astype(float)
    else:
        det_scores = np.ones(cost_matrix.shape[1], dtype=float)

    det_scores = np.expand_dims(det_scores, axis=0).repeat(
        cost_matrix.shape[0], axis=0
    )
    fuse_sim = iou_sim * det_scores
    fuse_cost = 1.0 - fuse_sim
    return fuse_cost


def fuse_motion(
    kf: KalmanFilter,
    cost_matrix: np.ndarray,
    tracks: Any,
    detections: Any,
    only_position: bool = False,
    lambda_: float = 0.98,
) -> np.ndarray:
    """
    Fuse Kalman filter gating distance with association cost matrix.

    Entries whose squared Mahalanobis distance exceeds Chi-square 95% threshold
    are gated out (cost set to 1e5).

    Args:
        kf: KalmanFilter instance.
        cost_matrix: Existing cost matrix (N, M).
        tracks: List of STrack objects.
        detections: List of STrack objects.
        only_position: Whether gating is only on (cx, cy).
        lambda_: Weight for motion cost fusion (0 <= lambda_ <= 1).

    Returns:
        np.ndarray: Updated cost matrix.
    """
    if cost_matrix.size == 0 or len(tracks) == 0 or len(detections) == 0:
        return cost_matrix

    gating_dim = 2 if only_position else 4
    gating_thresh = CHI2INV95.get(gating_dim, 9.4877)

    measurements = np.asarray([d.xyah for d in detections], dtype=float)
    cost_matrix = cost_matrix.copy()

    for row, track in enumerate(tracks):
        gating_distance = kf.gating_distance(
            track.mean, track.covariance, measurements, only_position=only_position
        )
        cost_matrix[row, gating_distance > gating_thresh] = 1e5

    return cost_matrix


# =============================================================================
# 3. Single Object Track Representation (STrack) & Pool Helpers
# =============================================================================


class TrackState:
    """State enumeration for tracked objects."""

    New = 0
    Tracked = 1
    Lost = 2
    Removed = 3


class STrack:
    """
    Single object tracklet representation.

    Attributes:
        track_id: Unique integer identifier.
        is_activated: Whether the track is confirmed and active.
        state: Current track state (TrackState).
        frame_id: Frame number of most recent update.
        start_frame: Frame number where track was initialized.
        tracklet_len: Number of consecutive frames tracked.
        score: Detection confidence score.
        class_id: Class integer index.
        mean: Kalman filter state mean vector [cx, cy, a, h, vx, vy, va, vh].
        covariance: Kalman filter state covariance matrix (8, 8).
    """

    _count: int = 0

    def __init__(
        self,
        tlwh: Union[np.ndarray, list, tuple],
        score: float,
        class_id: int = 0,
        feat: Optional[np.ndarray] = None,
    ) -> None:
        """
        Initialize STrack from bounding box in [top_left_x, top_left_y, width, height] format.

        Args:
            tlwh: Bounding box [x, y, w, h].
            score: Confidence score.
            class_id: Object class ID.
            feat: Optional appearance feature embedding.
        """
        self._tlwh = np.asarray(tlwh, dtype=float)
        self.kalman_filter: Optional[KalmanFilter] = None
        self.mean: Optional[np.ndarray] = None
        self.covariance: Optional[np.ndarray] = None
        self.is_activated: bool = False

        self.score: float = float(score)
        self.class_id: int = int(class_id)
        self.tracklet_len: int = 0
        self.state: int = TrackState.New

        self.track_id: int = 0
        self.frame_id: int = 0
        self.start_frame: int = 0

        # Optional appearance features
        self.curr_feat: Optional[np.ndarray] = feat
        self.smooth_feat: Optional[np.ndarray] = feat
        self.features: List[np.ndarray] = [feat] if feat is not None else []
        self.alpha: float = 0.9  # Exponential smoothing factor for features

    @classmethod
    def next_id(cls) -> int:
        """Generate auto-incrementing unique track ID."""
        cls._count += 1
        return cls._count

    @classmethod
    def reset_id(cls) -> None:
        """Reset auto ID counter to 0."""
        cls._count = 0

    @property
    def tlwh(self) -> np.ndarray:
        """Get current bounding box in [top_left_x, top_left_y, width, height] format."""
        if self.mean is None:
            return self._tlwh.copy()
        ret = self.mean[:4].copy()
        ret[2] *= ret[3]  # w = a * h
        ret[:2] -= ret[2:] / 2.0  # x = cx - w / 2, y = cy - h / 2
        return ret

    @property
    def tlbr(self) -> np.ndarray:
        """Get current bounding box in [x1, y1, x2, y2] format."""
        ret = self.tlwh
        ret[2] += ret[0]  # x2 = x1 + w
        ret[3] += ret[1]  # y2 = y1 + h
        return ret

    @property
    def xyah(self) -> np.ndarray:
        """Get current bounding box in [center_x, center_y, aspect_ratio, height] format."""
        ret = self.tlwh
        ret[:2] += ret[2:] / 2.0  # cx = x + w / 2, cy = y + h / 2
        ret[2] /= max(ret[3], 1e-6)  # a = w / h
        return ret

    def predict(self) -> None:
        """Predict the next state distribution using the Kalman filter."""
        if self.mean is None or self.covariance is None or self.kalman_filter is None:
            return

        mean_state = self.mean.copy()
        if self.state != TrackState.Tracked:
            # Dampen velocity if lost
            mean_state[7] = 0.0

        self.mean, self.covariance = self.kalman_filter.predict(
            mean_state, self.covariance
        )

    def activate(self, kalman_filter: KalmanFilter, frame_id: int) -> None:
        """
        Activate a new tracklet with an initial measurement.

        Args:
            kalman_filter: Shared KalmanFilter instance.
            frame_id: Current video frame ID.
        """
        self.kalman_filter = kalman_filter
        self.track_id = self.next_id()
        self.mean, self.covariance = self.kalman_filter.initiate(self.xyah)
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        self.is_activated = True
        self.frame_id = frame_id
        self.start_frame = frame_id

    def re_activate(
        self, new_track: "STrack", frame_id: int, new_id: bool = False
    ) -> None:
        """
        Re-activate a lost track with a new detection.

        Args:
            new_track: Detection wrapped in STrack.
            frame_id: Current frame ID.
            new_id: If True, assign a new track ID instead of preserving the old one.
        """
        if self.kalman_filter is None:
            self.kalman_filter = new_track.kalman_filter

        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, new_track.xyah
        )
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        self.is_activated = True
        self.frame_id = frame_id
        if new_id:
            self.track_id = self.next_id()
        self.score = new_track.score
        self.class_id = new_track.class_id
        self._update_features(new_track.curr_feat)

    def update(self, new_track: "STrack", frame_id: int) -> None:
        """
        Update a tracked tracklet with a new matched detection.

        Args:
            new_track: Detection wrapped in STrack.
            frame_id: Current frame ID.
        """
        self.frame_id = frame_id
        self.tracklet_len += 1

        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, new_track.xyah
        )
        self.state = TrackState.Tracked
        self.is_activated = True
        self.score = new_track.score
        self.class_id = new_track.class_id
        self._update_features(new_track.curr_feat)

    def mark_lost(self) -> None:
        """Mark track state as Lost."""
        self.state = TrackState.Lost

    def mark_removed(self) -> None:
        """Mark track state as Removed."""
        self.state = TrackState.Removed

    def _update_features(self, feat: Optional[np.ndarray]) -> None:
        """Smoothly update appearance embedding if provided."""
        if feat is None:
            return
        feat = feat / np.maximum(np.linalg.norm(feat), 1e-12)
        self.curr_feat = feat
        if self.smooth_feat is None:
            self.smooth_feat = feat
        else:
            self.smooth_feat = (
                self.alpha * self.smooth_feat + (1.0 - self.alpha) * feat
            )
            self.smooth_feat /= np.maximum(np.linalg.norm(self.smooth_feat), 1e-12)
        self.features.append(feat)

    def __repr__(self) -> str:
        return (
            f"STrack(id={self.track_id}, cls={self.class_id}, score={self.score:.2f}, "
            f"state={self.state}, len={self.tracklet_len})"
        )


def joint_stracks(tlista: List[STrack], tlistb: List[STrack]) -> List[STrack]:
    """
    Combine two lists of tracks, ensuring track IDs are unique.

    Args:
        tlista: First track list.
        tlistb: Second track list.

    Returns:
        List[STrack]: Combined list.
    """
    exists = set()
    res = []
    for t in tlista:
        exists.add(t.track_id)
        res.append(t)
    for t in tlistb:
        if t.track_id not in exists:
            exists.add(t.track_id)
            res.append(t)
    return res


def sub_stracks(tlista: List[STrack], tlistb: List[STrack]) -> List[STrack]:
    """
    Remove tracks from tlista that share track_id with any track in tlistb.

    Args:
        tlista: Source track list.
        tlistb: Reference track list.

    Returns:
        List[STrack]: Filtered track list.
    """
    remove_ids = {t.track_id for t in tlistb}
    return [t for t in tlista if t.track_id not in remove_ids]


def remove_duplicate_stracks(
    stracksa: List[STrack], stracksb: List[STrack]
) -> Tuple[List[STrack], List[STrack]]:
    """
    Remove duplicate tracks between two track pools based on high IoU overlap.

    Args:
        stracksa: Track pool A.
        stracksb: Track pool B.

    Returns:
        Tuple[List[STrack], List[STrack]]: Deduplicated track pools (A, B).
    """
    if len(stracksa) == 0 or len(stracksb) == 0:
        return stracksa, stracksb

    boxes_a = np.asarray([t.tlbr for t in stracksa], dtype=float)
    boxes_b = np.asarray([t.tlbr for t in stracksb], dtype=float)
    ious = bbox_ious(boxes_a, boxes_b)

    dupa, dupb = [], []
    for i in range(len(stracksa)):
        for j in range(len(stracksb)):
            if ious[i, j] > 0.85:
                # Retain the track with longer history
                time_a = stracksa[i].frame_id - stracksa[i].start_frame
                time_b = stracksb[j].frame_id - stracksb[j].start_frame
                if time_a > time_b:
                    dupb.append(j)
                else:
                    dupa.append(i)

    resa = [t for i, t in enumerate(stracksa) if i not in dupa]
    resb = [t for j, t in enumerate(stracksb) if j not in dupb]
    return resa, resb


# =============================================================================
# 4. Multi-Object Tracker (BYTETracker)
# =============================================================================


class BYTETracker:
    """
    ByteTrack: Multi-Object Tracker.

    Associates every detection box (both high-confidence and low-confidence)
    using a two-stage association strategy to robustly track objects through
    motion blur, conveyor occlusion, and sensor noise.

    Args:
        track_thresh: Confidence threshold for first-stage association (default: 0.5).
        track_buffer: Frames to keep lost tracks before removing (default: 30).
        match_thresh: Cost threshold for first-stage IoU association (default: 0.8).
        frame_rate: Video capture frame rate in FPS (default: 30).
    """

    def __init__(
        self,
        track_thresh: float = 0.5,
        track_buffer: int = 30,
        match_thresh: float = 0.8,
        frame_rate: int = 30,
    ) -> None:
        self.track_thresh = float(track_thresh)
        self.track_buffer = int(track_buffer)
        self.match_thresh = float(match_thresh)
        self.frame_rate = int(frame_rate)
        self.low_thresh = 0.1  # Threshold for low-confidence detections

        self.kalman_filter = KalmanFilter()
        self.frame_id: int = 0
        self.max_time_lost = int(self.frame_rate / 30.0 * self.track_buffer)

        # Track pools
        self.tracked_stracks: List[STrack] = []
        self.lost_stracks: List[STrack] = []
        self.removed_stracks: List[STrack] = []

    def reset(self) -> None:
        """Reset tracker state and auto ID counter."""
        self.frame_id = 0
        self.tracked_stracks.clear()
        self.lost_stracks.clear()
        self.removed_stracks.clear()
        STrack.reset_id()

    def update(
        self, detections: Optional[Union[np.ndarray, List[Any]]]
    ) -> List[STrack]:
        """
        Perform a tracking step for the current video frame.

        Args:
            detections: Bounding box detections in shape (N, 6):
                [x1, y1, x2, y2, score, class_id]
                or shape (N, 5):
                [x1, y1, x2, y2, score] (class_id defaults to 0).
                Can also be an empty array or None.

        Returns:
            List[STrack]: List of active, confirmed STracks for the current frame.
        """
        self.frame_id += 1
        activated_stracks: List[STrack] = []
        refind_stracks: List[STrack] = []
        lost_stracks: List[STrack] = []
        removed_stracks: List[STrack] = []

        # -------------------------------------------------------------
        # 1. Parse and partition detections into high and low confidence
        # -------------------------------------------------------------
        dets_high: List[STrack] = []
        dets_low: List[STrack] = []

        if detections is not None and len(detections) > 0:
            dets_arr = np.asarray(detections, dtype=float)
            if dets_arr.ndim == 1:
                dets_arr = dets_arr[np.newaxis, :]

            for row in dets_arr:
                x1, y1, x2, y2 = row[:4]
                score = float(row[4])
                class_id = int(row[5]) if len(row) > 5 else 0
                w = max(0.0, x2 - x1)
                h = max(1e-6, y2 - y1)
                strack = STrack([x1, y1, w, h], score, class_id=class_id)

                if score >= self.track_thresh:
                    dets_high.append(strack)
                elif score >= self.low_thresh:
                    dets_low.append(strack)

        # -------------------------------------------------------------
        # 2. Partition current tracks into confirmed and unconfirmed
        # -------------------------------------------------------------
        unconfirmed: List[STrack] = []
        tracked_stracks: List[STrack] = []
        for track in self.tracked_stracks:
            if not track.is_activated:
                unconfirmed.append(track)
            else:
                tracked_stracks.append(track)

        # -------------------------------------------------------------
        # 3. Predict next states with Kalman Filter
        # -------------------------------------------------------------
        strack_pool = joint_stracks(tracked_stracks, self.lost_stracks)
        for track in strack_pool:
            track.predict()
        for track in unconfirmed:
            track.predict()

        # -------------------------------------------------------------
        # 4. First Association: High-confidence detections
        # -------------------------------------------------------------
        dists = iou_distance(strack_pool, dets_high)
        dists = fuse_score(dists, dets_high)
        matches, u_track, u_detection = linear_assignment(
            dists, thresh=self.match_thresh
        )

        for itrack, idet in matches:
            track = strack_pool[itrack]
            det = dets_high[idet]
            if track.state == TrackState.Tracked:
                track.update(det, self.frame_id)
                activated_stracks.append(track)
            else:
                track.re_activate(det, self.frame_id, new_id=False)
                refind_stracks.append(track)

        # -------------------------------------------------------------
        # 5. Second Association: Low-confidence detections
        # -------------------------------------------------------------
        # Only match tracks that were currently Tracked (not already Lost)
        r_tracked_stracks = [
            strack_pool[i]
            for i in u_track
            if strack_pool[i].state == TrackState.Tracked
        ]
        dists_low = iou_distance(r_tracked_stracks, dets_low)
        matches_low, u_track_low, _ = linear_assignment(
            dists_low, thresh=0.5
        )

        for itrack, idet in matches_low:
            track = r_tracked_stracks[itrack]
            det = dets_low[idet]
            if track.state == TrackState.Tracked:
                track.update(det, self.frame_id)
                activated_stracks.append(track)
            else:
                track.re_activate(det, self.frame_id, new_id=False)
                refind_stracks.append(track)

        # Tracks unmatched after second association become Lost
        for it in u_track_low:
            track = r_tracked_stracks[it]
            if track.state != TrackState.Lost:
                track.mark_lost()
                lost_stracks.append(track)

        # -------------------------------------------------------------
        # 6. Deal with unconfirmed tracks & unmatched high-score dets
        # -------------------------------------------------------------
        rem_dets_high = [dets_high[i] for i in u_detection]
        dists_unconf = iou_distance(unconfirmed, rem_dets_high)
        dists_unconf = fuse_score(dists_unconf, rem_dets_high)
        matches_unconf, u_unconf, u_rem_dets = linear_assignment(
            dists_unconf, thresh=0.7
        )

        for itrack, idet in matches_unconf:
            unconfirmed[itrack].update(rem_dets_high[idet], self.frame_id)
            activated_stracks.append(unconfirmed[itrack])

        for it in u_unconf:
            track = unconfirmed[it]
            track.mark_removed()
            removed_stracks.append(track)

        # -------------------------------------------------------------
        # 7. Initialize new tracks from remaining high-confidence dets
        # -------------------------------------------------------------
        for idet in u_rem_dets:
            det = rem_dets_high[idet]
            if det.score >= self.track_thresh:
                det.activate(self.kalman_filter, self.frame_id)
                activated_stracks.append(det)

        # -------------------------------------------------------------
        # 8. Update lost tracks and remove stale tracks
        # -------------------------------------------------------------
        for track in self.lost_stracks:
            if self.frame_id - track.frame_id > self.max_time_lost:
                track.mark_removed()
                removed_stracks.append(track)

        # -------------------------------------------------------------
        # 9. Consolidate and prune track pools
        # -------------------------------------------------------------
        self.tracked_stracks = [
            t for t in self.tracked_stracks if t.state == TrackState.Tracked
        ]
        self.tracked_stracks = joint_stracks(
            self.tracked_stracks, activated_stracks
        )
        self.tracked_stracks = joint_stracks(
            self.tracked_stracks, refind_stracks
        )

        self.removed_stracks.extend(removed_stracks)
        self.lost_stracks = sub_stracks(
            self.lost_stracks, self.tracked_stracks
        )
        self.lost_stracks.extend(lost_stracks)
        self.lost_stracks = sub_stracks(
            self.lost_stracks, self.removed_stracks
        )

        # Remove duplicate overlaps between tracked and lost
        self.tracked_stracks, self.lost_stracks = remove_duplicate_stracks(
            self.tracked_stracks, self.lost_stracks
        )

        # Active output tracks
        output_stracks = [
            track for track in self.tracked_stracks if track.is_activated
        ]
        return output_stracks
