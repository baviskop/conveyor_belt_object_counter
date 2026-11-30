"""
Polygon Zone Object Counting System.

Implements multi-zone polygon counting for tracked objects:
- PolygonZone: Single polygonal counting zone tracking current and cumulative unique objects.
- ObjectCounter: Multi-zone manager supporting per-class statistics and OpenCV visualization.
"""

from typing import Any, Dict, List, Optional, Set, Tuple, Union

import cv2
import numpy as np


__all__ = ["PolygonZone", "ObjectCounter"]


def _extract_detection_info(det: Any) -> Tuple[Tuple[float, float, float, float], Optional[int], int, float]:
    """
    Extract bounding box (x1, y1, x2, y2), track_id, class_id, and score
    from a detection dictionary or STrack-like object.
    """
    if isinstance(det, dict):
        bbox = det.get("bbox", det.get("box", det.get("tlbr")))
        if bbox is None or len(bbox) < 4:
            raise ValueError("Detection dict must contain 'bbox' with at least 4 coordinates.")
        raw_id = det.get("track_id", det.get("id"))
        track_id = int(raw_id) if raw_id is not None else None
        class_id = int(det.get("class_id", det.get("cls", 0)))
        score = float(det.get("score", det.get("conf", 1.0)))
    elif hasattr(det, "tlbr"):
        bbox = det.tlbr
        raw_id = getattr(det, "track_id", None)
        track_id = int(raw_id) if raw_id is not None else None
        class_id = int(getattr(det, "class_id", 0))
        score = float(getattr(det, "score", 1.0))
    else:
        raise TypeError(f"Unsupported detection type: {type(det)}")

    x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    return (x1, y1, x2, y2), track_id, class_id, score


class PolygonZone:
    """
    A polygonal counting zone on the video frame.

    Tracks both objects currently inside the polygon and unique tracked objects
    that have ever entered the polygon.

    Args:
        polygon: Array-like polygon vertices of shape (N, 2) with N >= 3.
        color: BGR color tuple used for rendering this zone and its object markers.
        name: Human-readable zone label.
    """

    def __init__(
        self,
        polygon: Union[np.ndarray, List[Tuple[float, float]], List[List[float]]],
        color: Tuple[int, int, int] = (0, 255, 0),
        name: str = "Zone",
    ) -> None:
        pts = np.asarray(polygon)
        if pts.ndim == 3 and pts.shape[1] == 1 and pts.shape[2] == 2:
            pts = pts.reshape(-1, 2)
        if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] != 2:
            raise ValueError(f"polygon must have shape (N, 2) with N >= 3, got {pts.shape}.")

        self.polygon: np.ndarray = pts
        self._contour_f32: np.ndarray = np.ascontiguousarray(pts, dtype=np.float32)
        self._contour_i32: np.ndarray = np.ascontiguousarray(np.round(pts), dtype=np.int32)

        self.color: Tuple[int, int, int] = (int(color[0]), int(color[1]), int(color[2]))
        self.name: str = str(name)

        self.current_count: int = 0
        self.total_count: int = 0
        self.tracked_ids: Set[int] = set()
        self.seen_ids: Set[int] = set()

        # Centers of detections currently inside the zone (used for rendering dots)
        self._inside_centers: List[Tuple[int, int]] = []

    def contains(self, point: Tuple[float, float]) -> bool:
        """
        Test whether a point (x, y) lies inside or on the boundary of the polygon.

        Args:
            point: Query point (x, y).

        Returns:
            bool: True if inside or on edge, False otherwise.
        """
        pt = (float(point[0]), float(point[1]))
        return bool(cv2.pointPolygonTest(self._contour_f32, pt, False) >= 0)

    def update(self, detections: Optional[list]) -> List[int]:
        """
        Evaluate detections against this zone and update counts.

        Args:
            detections: List of detection dicts with keys:
                'bbox' (x1, y1, x2, y2), 'track_id', 'class_id', 'score'
                (or STrack-like objects).

        Returns:
            List[int]: Indices into `detections` whose centers fall inside this zone.
        """
        inside_indices: List[int] = []
        current_ids: Set[int] = set()
        untracked_inside: int = 0
        self._inside_centers.clear()

        if detections:
            for idx, det in enumerate(detections):
                (x1, y1, x2, y2), track_id, _, _ = _extract_detection_info(det)
                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0

                if self.contains((cx, cy)):
                    inside_indices.append(idx)
                    self._inside_centers.append((int(round(cx)), int(round(cy))))
                    if track_id is not None:
                        current_ids.add(track_id)
                        self.seen_ids.add(track_id)
                    else:
                        untracked_inside += 1

        self.tracked_ids = current_ids
        self.current_count = len(current_ids) + untracked_inside
        self.total_count = len(self.seen_ids)
        return inside_indices

    def reset(self) -> None:
        """Reset all zone counts and tracked ID sets."""
        self.current_count = 0
        self.total_count = 0
        self.tracked_ids.clear()
        self.seen_ids.clear()
        self._inside_centers.clear()

    def __repr__(self) -> str:
        return (
            f"PolygonZone(name='{self.name}', current={self.current_count}, "
            f"total={self.total_count}, color={self.color})"
        )


class ObjectCounter:
    """
    Multi-zone polygon object counter with per-class tracking and OpenCV visualization.

    Args:
        class_names: Optional mapping of integer class IDs to class name strings.
    """

    DEFAULT_COLORS: Tuple[Tuple[int, int, int], ...] = (
        (0, 255, 0),      # Green
        (255, 0, 0),      # Blue
        (0, 165, 255),    # Orange
        (255, 0, 255),    # Magenta
        (255, 255, 0),    # Cyan
        (0, 0, 255),      # Red
        (0, 255, 255),    # Yellow
        (147, 20, 255),   # Deep Pink
    )

    def __init__(self, class_names: Optional[Union[Dict[int, str], List[str], Tuple[str, ...]]] = None) -> None:
        self.zones: List[PolygonZone] = []
        if class_names is None:
            self.class_names: Dict[int, str] = {}
        elif isinstance(class_names, dict):
            self.class_names = {int(k): str(v) for k, v in class_names.items()}
        elif isinstance(class_names, (list, tuple)):
            self.class_names = {i: str(v) for i, v in enumerate(class_names)}
        else:
            raise TypeError(f"Unsupported class_names type: {type(class_names)}")

        self.class_counts: Dict[str, int] = {}
        self._seen_ids: Set[int] = set()
        self._current_ids: Set[int] = set()

    def get_class_name(self, class_id: int) -> str:
        """Resolve an integer class ID to its display name."""
        return self.class_names.get(int(class_id), f"class_{class_id}")

    def add_zone(
        self,
        polygon: Union[np.ndarray, List[Tuple[float, float]], List[List[float]]],
        color: Optional[Tuple[int, int, int]] = None,
        name: Optional[str] = None,
    ) -> PolygonZone:
        """
        Add a new polygon counting zone.

        Auto-assigns a distinct BGR color and sequential name if not provided.
        """
        if color is None:
            color = self.DEFAULT_COLORS[len(self.zones) % len(self.DEFAULT_COLORS)]
        if name is None:
            name = f"Zone {len(self.zones) + 1}"

        zone = PolygonZone(polygon=polygon, color=color, name=name)
        self.zones.append(zone)
        return zone

    def update(self, detections: Optional[list]) -> List[Dict[str, Any]]:
        """
        Update all polygon zones with the current frame's tracked detections.

        Args:
            detections: List of detection dicts with keys:
                'bbox' (x1, y1, x2, y2), 'track_id', 'class_id', 'score'
                (or STrack-like objects).

        Returns:
            List[Dict[str, Any]]: Per-zone status dicts for visualization and reporting.
        """
        dets = list(detections) if detections is not None else []
        parsed_meta = [_extract_detection_info(det) for det in dets]

        self._current_ids.clear()
        zone_results: List[Dict[str, Any]] = []

        for zone in self.zones:
            inside_indices = zone.update(dets)

            for idx in inside_indices:
                _, track_id, class_id, _ = parsed_meta[idx]
                if track_id is not None:
                    self._current_ids.add(track_id)
                    if track_id not in self._seen_ids:
                        self._seen_ids.add(track_id)
                        cls_name = self.get_class_name(class_id)
                        self.class_counts[cls_name] = self.class_counts.get(cls_name, 0) + 1

            zone_results.append({
                "name": zone.name,
                "color": zone.color,
                "current_count": zone.current_count,
                "total_count": zone.total_count,
                "inside_indices": inside_indices,
                "tracked_ids": set(zone.tracked_ids),
            })

        return zone_results

    def get_summary(self) -> Dict[str, Any]:
        """
        Return summary statistics: total counts, per-zone counts, and per-class counts.
        """
        zone_counts: Dict[str, Dict[str, int]] = {}
        for idx, zone in enumerate(self.zones):
            key = zone.name if zone.name not in zone_counts else f"{zone.name}_{idx + 1}"
            zone_counts[key] = {
                "current_count": zone.current_count,
                "total_count": zone.total_count,
            }

        return {
            "total_count": len(self._seen_ids),
            "current_count": sum(z.current_count for z in self.zones),
            "zone_counts": zone_counts,
            "class_counts": dict(self.class_counts),
        }

    def reset(self) -> None:
        """Reset counts across all zones and per-class totals."""
        for zone in self.zones:
            zone.reset()
        self.class_counts.clear()
        self._seen_ids.clear()
        self._current_ids.clear()

    def draw(
        self,
        frame: np.ndarray,
        alpha: float = 0.3,
        show_total: bool = True,
    ) -> np.ndarray:
        """
        Draw all counting zones, object center markers, and count numbers on the frame.

        Args:
            frame: BGR image frame as np.ndarray.
            alpha: Transparency weight for polygon fill (default: 0.3).
            show_total: If True, display unique cumulative count (total_count);
                        if False, display live occupancy count (current_count).

        Returns:
            np.ndarray: Annotated BGR frame copy.
        """
        if frame is None or frame.size == 0:
            return frame

        annotated = frame.copy()
        if not self.zones:
            return annotated

        # Semi-transparent polygon fill across all zones
        overlay = annotated.copy()
        for zone in self.zones:
            cv2.fillPoly(overlay, [zone._contour_i32], zone.color)
        cv2.addWeighted(overlay, alpha, annotated, 1.0 - alpha, 0.0, dst=annotated)

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1.5
        text_thickness = 3
        frame_h, frame_w = annotated.shape[:2]

        for zone in self.zones:
            # Zone border
            cv2.polylines(
                annotated,
                [zone._contour_i32],
                isClosed=True,
                color=zone.color,
                thickness=3,
                lineType=cv2.LINE_AA,
            )

            # Dot markers at centers of objects inside this zone (colored ring + bright core)
            for cx, cy in zone._inside_centers:
                cv2.circle(
                    annotated,
                    (cx, cy),
                    radius=6,
                    color=zone.color,
                    thickness=-1,
                    lineType=cv2.LINE_AA,
                )
                cv2.circle(
                    annotated,
                    (cx, cy),
                    radius=2,
                    color=(255, 255, 255),
                    thickness=-1,
                    lineType=cv2.LINE_AA,
                )

            # Large bold yellow count number positioned above the top of the polygon
            count_val = zone.total_count if show_total else zone.current_count
            text = str(count_val)
            (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, text_thickness)

            min_x = int(np.min(zone._contour_i32[:, 0]))
            max_x = int(np.max(zone._contour_i32[:, 0]))
            min_y = int(np.min(zone._contour_i32[:, 1]))
            center_x = (min_x + max_x) // 2

            text_x = max(5, min(frame_w - text_w - 5, center_x - text_w // 2))
            text_y = max(text_h + 5, min_y - 12)

            # Dark outline + bold yellow foreground (BGR: 0, 255, 255)
            cv2.putText(
                annotated,
                text,
                (text_x, text_y),
                font,
                font_scale,
                (0, 0, 0),
                text_thickness + 2,
                cv2.LINE_AA,
            )
            cv2.putText(
                annotated,
                text,
                (text_x, text_y),
                font,
                font_scale,
                (0, 255, 255),
                text_thickness,
                cv2.LINE_AA,
            )

        return annotated
