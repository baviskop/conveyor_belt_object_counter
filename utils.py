"""
Consolidated utility module for YOLO11 object detection, data augmentation,
dataset loading, visualization, and evaluation metrics.
"""

import math
import os
import random
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader, Dataset


# ══════════════════════════════════════════════
# Data Augmentation
# ══════════════════════════════════════════════


def letterbox(
    im: np.ndarray,
    new_shape: Union[int, Tuple[int, int]] = (640, 640),
    color: Tuple[int, int, int] = (114, 114, 114),
    auto: bool = True,
    scaleFill: bool = False,
    scaleup: bool = True,
    stride: int = 32,
) -> Tuple[np.ndarray, Tuple[float, float], Tuple[float, float]]:
    """
    Resize and pad image while meeting stride-multiple constraints.

    Returns:
        im: letterboxed image
        ratio: (ratio_w, ratio_h)
        (dw, dh): padding in pixels
    """
    shape = im.shape[:2]  # current shape [height, width]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    # Scale ratio (new / old)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scaleup:  # only scale down, do not scale up (for better test mAP)
        r = min(r, 1.0)

    # Compute padding
    ratio = r, r
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  # wh padding

    if auto:  # minimum rectangle
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)  # wh padding
    elif scaleFill:  # stretch
        dw, dh = 0.0, 0.0
        new_unpad = (new_shape[1], new_shape[0])
        ratio = new_shape[1] / shape[1], new_shape[0] / shape[0]

    dw /= 2  # divide padding into 2 sides
    dh /= 2

    if shape[::-1] != new_unpad:  # resize
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)

    return im, ratio, (dw, dh)


def random_hsv(
    img: np.ndarray,
    h_gain: float = 0.015,
    s_gain: float = 0.7,
    v_gain: float = 0.4,
) -> np.ndarray:
    """
    Random HSV augmentation.

    Args:
        img: np.ndarray (H, W, 3) in BGR format (uint8)
        h_gain: hue gain (fraction of 180, random in [-h_gain*180, h_gain*180])
        s_gain: saturation gain (multiplier random in [1 - s_gain, 1 + s_gain])
        v_gain: value gain (multiplier random in [1 - v_gain, 1 + v_gain])

    Returns:
        img: augmented BGR image (np.ndarray)
    """
    if img is None or img.size == 0:
        return img
    if h_gain == 0 and s_gain == 0 and v_gain == 0:
        return img.copy()

    h_delta = random.uniform(-h_gain, h_gain) * 180.0
    s_scale = random.uniform(max(0.0, 1.0 - s_gain), 1.0 + s_gain)
    v_scale = random.uniform(max(0.0, 1.0 - v_gain), 1.0 + v_gain)

    img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(img_hsv)

    # Hue adjustment (in OpenCV HSV, H in [0, 179])
    h = ((h.astype(np.int32) + int(round(h_delta))) % 180).astype(np.uint8)
    # Saturation adjustment [0, 255]
    s = np.clip(s.astype(np.float32) * s_scale, 0, 255).astype(np.uint8)
    # Value adjustment [0, 255]
    v = np.clip(v.astype(np.float32) * v_scale, 0, 255).astype(np.uint8)

    img_augmented = cv2.merge((h, s, v))
    return cv2.cvtColor(img_augmented, cv2.COLOR_HSV2BGR)


def random_flip_lr(
    img: np.ndarray,
    labels: Optional[np.ndarray],
    p: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Horizontal flip with probability p.
    Adjust labels: cx = 1.0 - cx.

    Args:
        img: np.ndarray (H, W, 3) in BGR format
        labels: np.ndarray (N, 5) [class_id, cx, cy, w, h] normalized to [0, 1]
        p: float, probability of flipping

    Returns:
        img: (H, W, 3) image
        labels: (N, 5) adjusted labels array
    """
    if labels is None:
        labels = np.zeros((0, 5), dtype=np.float32)
    else:
        labels = np.array(labels, dtype=np.float32, copy=True)
        if labels.ndim == 1 and labels.size == 5:
            labels = labels.reshape(1, 5)

    if random.random() < p:
        img = np.ascontiguousarray(cv2.flip(img, 1))
        if len(labels) > 0:
            labels[:, 1] = 1.0 - labels[:, 1]

    return img, labels


def random_perspective(
    img: np.ndarray,
    labels: Optional[np.ndarray],
    degrees: float = 0.0,
    translate: float = 0.1,
    scale: float = 0.5,
    shear: float = 0.0,
    perspective: float = 0.0,
    border: Tuple[int, int] = (0, 0),
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Random affine transform + perspective.
    Adjusts bounding box labels and filters out boxes that fall outside the image.

    Args:
        img: np.ndarray (H, W, 3)
        labels: np.ndarray (N, 5) [class_id, cx, cy, w, h] normalized
        degrees: float, rotation angle in degrees (+/-)
        translate: float, translation fraction (+/-)
        scale: float, scale gain (+/-) -> scale factor in [1-scale, 1+scale]
        shear: float, shear angle in degrees (+/-)
        perspective: float, perspective factor (+/-)
        border: tuple (h_border, w_border)

    Returns:
        img_warped: transformed image
        new_labels: (M, 5) adjusted and filtered bounding boxes [class_id, cx, cy, w, h] normalized
    """
    if labels is None:
        labels = np.zeros((0, 5), dtype=np.float32)
    else:
        labels = np.array(labels, dtype=np.float32, copy=True)
        if labels.ndim == 1 and labels.size == 5:
            labels = labels.reshape(1, 5)

    orig_h, orig_w = img.shape[:2]
    height = orig_h + border[0] * 2
    width = orig_w + border[1] * 2

    # Center matrix (moves origin to image center)
    C = np.eye(3)
    C[0, 2] = -orig_w / 2.0
    C[1, 2] = -orig_h / 2.0

    # Perspective matrix
    P = np.eye(3)
    P[2, 0] = random.uniform(-perspective, perspective)
    P[2, 1] = random.uniform(-perspective, perspective)

    # Rotation and Scale matrix
    R = np.eye(3)
    a = random.uniform(-degrees, degrees)
    s = random.uniform(max(0.1, 1.0 - scale), 1.0 + scale)
    R[:2] = cv2.getRotationMatrix2D(angle=a, center=(0, 0), scale=s)

    # Shear matrix
    S = np.eye(3)
    S[0, 1] = math.tan(math.radians(random.uniform(-shear, shear)))
    S[1, 0] = math.tan(math.radians(random.uniform(-shear, shear)))

    # Translation matrix (moves origin to destination center + random translation)
    T = np.eye(3)
    T[0, 2] = width / 2.0 + random.uniform(-translate, translate) * width
    T[1, 2] = height / 2.0 + random.uniform(-translate, translate) * height

    # Combined transformation matrix
    M = T @ S @ R @ P @ C

    # Apply warp
    if perspective != 0.0 or P[2, 0] != 0.0 or P[2, 1] != 0.0:
        img_warped = cv2.warpPerspective(
            img, M, dsize=(width, height), flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114)
        )
    else:
        img_warped = cv2.warpAffine(
            img, M[:2], dsize=(width, height), flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114)
        )

    # Transform labels
    n = len(labels)
    if n == 0:
        return img_warped, np.zeros((0, 5), dtype=np.float32)

    # Convert normalized cx, cy, w, h to corners in original pixel coordinates
    cx = labels[:, 1] * orig_w
    cy = labels[:, 2] * orig_h
    bw = labels[:, 3] * orig_w
    bh = labels[:, 4] * orig_h

    x1 = cx - bw / 2.0
    y1 = cy - bh / 2.0
    x2 = cx + bw / 2.0
    y2 = cy + bh / 2.0

    # 4 corners: (n, 4, 2)
    corners = np.stack([
        np.column_stack([x1, y1]),
        np.column_stack([x2, y1]),
        np.column_stack([x2, y2]),
        np.column_stack([x1, y2]),
    ], axis=1)

    # Reshape and convert to homogeneous coordinates (n*4, 3)
    corners_homo = np.concatenate([corners.reshape(-1, 2), np.ones((n * 4, 1))], axis=1)

    # Apply matrix transformation
    transformed = corners_homo @ M.T

    # Perspective division
    z = transformed[:, 2:3]
    eps = 1e-7
    z = np.where(np.abs(z) < eps, np.sign(z + 1e-9) * eps, z)
    xy_trans = (transformed[:, :2] / z).reshape(n, 4, 2)

    # Compute bounding boxes around transformed corners
    new_x1 = np.min(xy_trans[:, :, 0], axis=1)
    new_y1 = np.min(xy_trans[:, :, 1], axis=1)
    new_x2 = np.max(xy_trans[:, :, 0], axis=1)
    new_y2 = np.max(xy_trans[:, :, 1], axis=1)

    # Clip coordinates to destination image dimensions
    new_x1_c = np.clip(new_x1, 0, width)
    new_y1_c = np.clip(new_y1, 0, height)
    new_x2_c = np.clip(new_x2, 0, width)
    new_y2_c = np.clip(new_y2, 0, height)

    box_w = new_x2_c - new_x1_c
    box_h = new_y2_c - new_y1_c
    box_area = box_w * box_h

    orig_area = bw * bh
    area_ratio = box_area / (orig_area * (s ** 2) + 1e-16)
    ar = np.maximum(box_w / (box_h + 1e-16), box_h / (box_w + 1e-16))

    # Keep boxes that are inside the image and meet minimum size criteria
    valid = (box_w > 2) & (box_h > 2) & (box_area > 4) & (ar < 20) & (area_ratio > 0.1)

    if not np.any(valid):
        return img_warped, np.zeros((0, 5), dtype=np.float32)

    cls_keep = labels[valid, 0]
    norm_cx = ((new_x1_c[valid] + new_x2_c[valid]) / 2.0) / width
    norm_cy = ((new_y1_c[valid] + new_y2_c[valid]) / 2.0) / height
    norm_w = box_w[valid] / width
    norm_h = box_h[valid] / height

    new_labels = np.column_stack([cls_keep, norm_cx, norm_cy, norm_w, norm_h]).astype(np.float32)
    return img_warped, new_labels


def _load_sample_for_mosaic(dataset, idx: int) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Helper to extract an image and labels from various dataset types."""
    try:
        if hasattr(dataset, "load_image") and hasattr(dataset, "load_labels"):
            return dataset.load_image(idx), dataset.load_labels(idx)
        elif hasattr(dataset, "img_files") and hasattr(dataset, "label_files"):
            img_path = dataset.img_files[idx]
            img = cv2.imread(img_path)
            lbl_path = dataset.label_files[idx]
            labels = []
            if os.path.exists(lbl_path):
                with open(lbl_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            parts = line.split()
                            if len(parts) >= 5:
                                labels.append([float(x) for x in parts[:5]])
            labels = np.array(labels, dtype=np.float32).reshape(-1, 5) if labels else np.zeros((0, 5), dtype=np.float32)
            return img, labels
        else:
            sample = dataset[idx]
            img = sample[0]
            if isinstance(img, torch.Tensor):
                img = (img.permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            labels = sample[1]
            if isinstance(labels, torch.Tensor):
                labels = labels.cpu().numpy()
            return img, labels
    except Exception:
        return None, None


def mosaic_augmentation(
    dataset,
    index: int,
    img_size: int = 640,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    4-image mosaic augmentation.
    Picks 3 random images + current index, places them in a 2x2 grid around a random center,
    and merges/adjusts bounding box labels.

    Args:
        dataset: Dataset object or indexable collection providing load_image/load_labels or img_files/label_files
        index: int, index of the base image
        img_size: int, target output dimension (width and height)

    Returns:
        mosaic_img: np.ndarray (img_size, img_size, 3) in BGR format
        merged_labels: np.ndarray (N, 5) [class_id, cx, cy, w, h] normalized to [0, 1]
    """
    s = img_size
    n_samples = len(dataset)
    indices = [index] + [random.randint(0, n_samples - 1) for _ in range(3)]

    # Random center point between 0.5*s and 1.5*s on 2s canvas
    yc = int(random.uniform(0.5 * s, 1.5 * s))
    xc = int(random.uniform(0.5 * s, 1.5 * s))

    # 2s x 2s base canvas with gray (114) fill
    img4 = np.full((s * 2, s * 2, 3), 114, dtype=np.uint8)
    labels4 = []

    for i, idx in enumerate(indices):
        img, labels = _load_sample_for_mosaic(dataset, idx)
        if img is None:
            continue
        h0, w0 = img.shape[:2]
        if h0 == 0 or w0 == 0:
            continue

        # Scale image so that max dimension is s
        r = s / max(h0, w0)
        if r != 1.0:
            img = cv2.resize(img, (int(round(w0 * r)), int(round(h0 * r))), interpolation=cv2.INTER_LINEAR)
        h, w = img.shape[:2]

        # Place image in 2x2 grid around (xc, yc)
        if i == 0:  # Top-left (bottom-right at xc, yc)
            x1a, y1a, x2a, y2a = max(xc - w, 0), max(yc - h, 0), xc, yc
            x1b, y1b, x2b, y2b = w - (x2a - x1a), h - (y2a - y1a), w, h
        elif i == 1:  # Top-right (bottom-left at xc, yc)
            x1a, y1a, x2a, y2a = xc, max(yc - h, 0), min(xc + w, s * 2), yc
            x1b, y1b, x2b, y2b = 0, h - (y2a - y1a), min(w, x2a - x1a), h
        elif i == 2:  # Bottom-left (top-right at xc, yc)
            x1a, y1a, x2a, y2a = max(xc - w, 0), yc, xc, min(s * 2, yc + h)
            x1b, y1b, x2b, y2b = w - (x2a - x1a), 0, w, min(y2a - y1a, h)
        elif i == 3:  # Bottom-right (top-left at xc, yc)
            x1a, y1a, x2a, y2a = xc, yc, min(xc + w, s * 2), min(s * 2, yc + h)
            x1b, y1b, x2b, y2b = 0, 0, min(w, x2a - x1a), min(h, y2a - y1a)

        img4[y1a:y2a, x1a:x2a] = img[y1b:y2b, x1b:x2b]
        padw = x1a - x1b
        padh = y1a - y1b

        # Adjust label bounding boxes
        if labels is not None and len(labels) > 0:
            labels = np.array(labels, dtype=np.float32).reshape(-1, 5)
            # Convert normalized coordinates to scaled image pixel coordinates
            bx = labels[:, 1] * w
            by = labels[:, 2] * h
            bw = labels[:, 3] * w
            bh = labels[:, 4] * h

            # Offset to img4 canvas
            lx1 = bx - bw / 2.0 + padw
            ly1 = by - bh / 2.0 + padh
            lx2 = bx + bw / 2.0 + padw
            ly2 = by + bh / 2.0 + padh

            lbl_canvas = np.column_stack([labels[:, 0], lx1, ly1, lx2, ly2])
            labels4.append(lbl_canvas)

    # Crop central s x s region from 2s x 2s canvas
    mosaic_img = img4[s // 2 : s // 2 + s, s // 2 : s // 2 + s]
    crop_x = s // 2
    crop_y = s // 2

    if len(labels4) > 0:
        labels4 = np.concatenate(labels4, axis=0)
        # Shift coordinates relative to cropped s x s image
        cx1 = labels4[:, 1] - crop_x
        cy1 = labels4[:, 2] - crop_y
        cx2 = labels4[:, 3] - crop_x
        cy2 = labels4[:, 4] - crop_y

        # Clip to [0, s]
        cx1_c = np.clip(cx1, 0, s)
        cy1_c = np.clip(cy1, 0, s)
        cx2_c = np.clip(cx2, 0, s)
        cy2_c = np.clip(cy2, 0, s)

        bw = cx2_c - cx1_c
        bh = cy2_c - cy1_c
        orig_w = labels4[:, 3] - labels4[:, 1]
        orig_h = labels4[:, 4] - labels4[:, 2]

        valid = (bw > 2) & (bh > 2) & ((bw * bh) / (orig_w * orig_h + 1e-16) > 0.1)
        if np.any(valid):
            norm_cx = ((cx1_c[valid] + cx2_c[valid]) / 2.0) / s
            norm_cy = ((cy1_c[valid] + cy2_c[valid]) / 2.0) / s
            norm_w = bw[valid] / s
            norm_h = bh[valid] / s
            cls_ids = labels4[valid, 0]
            merged_labels = np.column_stack([cls_ids, norm_cx, norm_cy, norm_w, norm_h]).astype(np.float32)
        else:
            merged_labels = np.zeros((0, 5), dtype=np.float32)
    else:
        merged_labels = np.zeros((0, 5), dtype=np.float32)

    return mosaic_img, merged_labels


mosaic = mosaic_augmentation


# ══════════════════════════════════════════════
# Box Operations & NMS
# ══════════════════════════════════════════════


def xywh2xyxy(x: Union[torch.Tensor, np.ndarray]) -> Union[torch.Tensor, np.ndarray]:
    """
    Convert bounding box coordinates from (x_c, y_c, w, h) to (x1, y1, x2, y2).

    Args:
        x: torch.Tensor or np.ndarray with last dimension >= 4

    Returns:
        y: converted bounding box coordinates
    """
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[..., 0] = x[..., 0] - x[..., 2] / 2  # top left x
    y[..., 1] = x[..., 1] - x[..., 3] / 2  # top left y
    y[..., 2] = x[..., 0] + x[..., 2] / 2  # bottom right x
    y[..., 3] = x[..., 1] + x[..., 3] / 2  # bottom right y
    return y


def xyxy2xywh(x: Union[torch.Tensor, np.ndarray]) -> Union[torch.Tensor, np.ndarray]:
    """
    Convert bounding box coordinates from (x1, y1, x2, y2) to (x_c, y_c, w, h).

    Args:
        x: torch.Tensor or np.ndarray with last dimension >= 4

    Returns:
        y: converted bounding box coordinates
    """
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[..., 0] = (x[..., 0] + x[..., 2]) / 2  # x center
    y[..., 1] = (x[..., 1] + x[..., 3]) / 2  # y center
    y[..., 2] = x[..., 2] - x[..., 0]        # width
    y[..., 3] = x[..., 3] - x[..., 1]        # height
    return y


def clip_boxes(boxes: Union[torch.Tensor, np.ndarray], shape: Tuple[int, int]) -> Union[torch.Tensor, np.ndarray]:
    """
    Clip bounding box coordinates to image boundaries.

    Args:
        boxes: torch.Tensor or np.ndarray (..., 4) [x1, y1, x2, y2]
        shape: tuple (height, width)
    """
    if isinstance(boxes, torch.Tensor):
        boxes[..., 0].clamp_(0, shape[1])  # x1
        boxes[..., 1].clamp_(0, shape[0])  # y1
        boxes[..., 2].clamp_(0, shape[1])  # x2
        boxes[..., 3].clamp_(0, shape[0])  # y2
    else:
        boxes[..., 0] = np.clip(boxes[..., 0], 0, shape[1])
        boxes[..., 1] = np.clip(boxes[..., 1], 0, shape[0])
        boxes[..., 2] = np.clip(boxes[..., 2], 0, shape[1])
        boxes[..., 3] = np.clip(boxes[..., 3], 0, shape[0])
    return boxes


def scale_boxes(
    img1_shape: Tuple[int, int],
    boxes: Union[torch.Tensor, np.ndarray],
    img0_shape: Tuple[int, int],
    ratio_pad: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None,
) -> Union[torch.Tensor, np.ndarray]:
    """
    Rescale coordinates (xyxy) from img1_shape (letterboxed) to img0_shape (original).

    Args:
        img1_shape: tuple (height, width) letterboxed image shape
        boxes: torch.Tensor or np.ndarray [..., 4]
        img0_shape: tuple (height, width) original image shape
        ratio_pad: optional tuple ((r_w, r_h), (dw, dh))

    Returns:
        boxes: rescaled boxes clipped to img0_shape
    """
    if ratio_pad is None:  # calculate from img0_shape
        gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])  # gain = old / new
        pad = (img1_shape[1] - img0_shape[1] * gain) / 2, (img1_shape[0] - img0_shape[0] * gain) / 2  # wh padding
    else:
        gain = ratio_pad[0][0]
        pad = ratio_pad[1]

    boxes[..., [0, 2]] -= pad[0]  # x padding
    boxes[..., [1, 3]] -= pad[1]  # y padding
    boxes[..., :4] /= gain

    clip_boxes(boxes, img0_shape)
    return boxes


def box_iou(box1: Union[torch.Tensor, np.ndarray], box2: Union[torch.Tensor, np.ndarray]) -> Union[torch.Tensor, np.ndarray]:
    """
    Return intersection-over-union (Jaccard index) between two sets of boxes.
    Both box1 and box2 are in (x1, y1, x2, y2) format.

    Args:
        box1 (torch.Tensor or np.ndarray): Ground truth or detection boxes, shape (N, 4)
        box2 (torch.Tensor or np.ndarray): Ground truth or detection boxes, shape (M, 4)

    Returns:
        iou (torch.Tensor or np.ndarray): Pairwise IoU matrix of shape (N, M)
    """
    is_numpy = isinstance(box1, np.ndarray) or isinstance(box2, np.ndarray)
    if isinstance(box1, np.ndarray):
        box1 = torch.from_numpy(box1)
    if isinstance(box2, np.ndarray):
        box2 = torch.from_numpy(box2)

    box1 = box1.float()
    box2 = box2.float()

    n = box1.shape[0]
    m = box2.shape[0]
    if n == 0 or m == 0:
        res = torch.zeros((n, m), dtype=torch.float32, device=box1.device)
        return res.cpu().numpy() if is_numpy else res

    # Area of each box: (x2 - x1) * (y2 - y1)
    area1 = (box1[:, 2] - box1[:, 0]).clamp(min=0) * (box1[:, 3] - box1[:, 1]).clamp(min=0)
    area2 = (box2[:, 2] - box2[:, 0]).clamp(min=0) * (box2[:, 3] - box2[:, 1]).clamp(min=0)

    # Intersection coordinates
    inter_x1 = torch.max(box1[:, None, 0], box2[:, 0])
    inter_y1 = torch.max(box1[:, None, 1], box2[:, 1])
    inter_x2 = torch.min(box1[:, None, 2], box2[:, 2])
    inter_y2 = torch.min(box1[:, None, 3], box2[:, 3])

    inter = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)
    union = area1[:, None] + area2 - inter
    iou = inter / (union + 1e-16)

    return iou.cpu().numpy() if is_numpy else iou


def non_max_suppression(
    prediction,
    conf_thres: float = 0.25,
    iou_thres: float = 0.45,
    classes: Optional[List[int]] = None,
    agnostic: bool = False,
    multi_label: bool = False,
    max_det: int = 300,
    nc: Optional[int] = None,
) -> List[torch.Tensor]:
    """
    Performs Non-Maximum Suppression (NMS) on inference results.

    Args:
        prediction: torch.Tensor of shape (batch_size, 4 + nc, num_candidates) or (batch_size, num_candidates, 4 + nc)
        conf_thres: float, confidence threshold (0.0 to 1.0)
        iou_thres: float, IoU threshold for NMS
        classes: list of int, filter by class IDs
        agnostic: bool, class-agnostic NMS
        multi_label: bool, allow multiple labels per box
        max_det: int, maximum number of detections per image
        nc: int, number of classes (optional)

    Returns:
        output: list of torch.Tensor with length = batch_size.
                Each tensor is shape (N, 6) with columns: [x1, y1, x2, y2, conf, cls]
    """
    if isinstance(prediction, (list, tuple)):
        prediction = prediction[0]

    bs = prediction.shape[0]
    if prediction.shape[1] < prediction.shape[2]:
        prediction = prediction.transpose(1, 2)

    output = [torch.zeros((0, 6), device=prediction.device)] * bs

    for xi, x in enumerate(prediction):
        box = x[:, :4]
        cls_scores = x[:, 4:] if nc is None else x[:, 4 : 4 + nc]

        # Apply sigmoid if raw logits are provided
        if cls_scores.numel() > 0 and (cls_scores.max() > 1.0 or cls_scores.min() < 0.0):
            cls_scores = cls_scores.sigmoid()

        if multi_label:
            i, j = (cls_scores > conf_thres).nonzero(as_tuple=False).T
            x_cand = torch.cat((box[i], cls_scores[i, j, None], j[:, None].float()), 1)
        else:
            conf, j = cls_scores.max(1, keepdim=True)
            x_cand = torch.cat((box, conf, j.float()), 1)[conf.view(-1) > conf_thres]

        # Filter by class if requested
        if classes is not None:
            x_cand = x_cand[(x_cand[:, 5:6] == torch.tensor(classes, device=x_cand.device)).any(1)]

        n = x_cand.shape[0]
        if not n:
            continue

        if n > 30000:  # excess boxes safeguard
            x_cand = x_cand[x_cand[:, 4].argsort(descending=True)[:30000]]

        # Batched NMS via class offset
        c = x_cand[:, 5:6] * (0 if agnostic else 7680)
        boxes = x_cand[:, :4] + c
        scores = x_cand[:, 4]
        i = torchvision.ops.nms(boxes, scores, iou_thres)
        if i.shape[0] > max_det:
            i = i[:max_det]

        output[xi] = x_cand[i]

    return output


# ══════════════════════════════════════════════
# Dataset & DataLoader
# ══════════════════════════════════════════════


class YOLODataset(Dataset):
    """
    Custom PyTorch Dataset for YOLO training.
    Loads images and corresponding YOLO formatted labels (class_id cx cy w h normalized).
    Applies optional data augmentations and letterbox resizing.
    """

    def __init__(
        self,
        img_dir: str,
        label_dir: Optional[str] = None,
        img_size: int = 640,
        augment: bool = False,
        mosaic_prob: float = 0.5,
    ):
        """
        Args:
            img_dir: Directory containing images (JPG/PNG/BMP)
            label_dir: Directory containing YOLO format label TXT files (optional, auto-derived if None)
            img_size: Target image size (int)
            augment: Whether to apply data augmentations
            mosaic_prob: Probability of applying 4-image mosaic when augment is True
        """
        self.img_dir = img_dir
        if label_dir is None:
            norm_dir = os.path.normpath(img_dir)
            parts = norm_dir.split(os.sep)
            if "images" in parts:
                idx = len(parts) - 1 - parts[::-1].index("images")
                parts[idx] = "labels"
                label_dir = os.sep.join(parts)
            else:
                label_dir = norm_dir.replace("images", "labels")
        self.label_dir = label_dir
        self.img_size = img_size
        self.augment = augment
        self.mosaic_prob = float(mosaic_prob) if augment else 0.0

        # Find all jpg/png/jpeg/bmp images
        valid_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".JPEG", ".PNG", ".BMP")
        self.img_files: List[str] = []
        if os.path.exists(img_dir):
            for root, _, files in os.walk(img_dir):
                for file in files:
                    if file.endswith(valid_extensions):
                        self.img_files.append(os.path.join(root, file))
            self.img_files = sorted(list(set(self.img_files)))

        # Find corresponding label files
        self.label_files: List[str] = []
        for img_path in self.img_files:
            rel_name = os.path.splitext(os.path.basename(img_path))[0] + ".txt"
            direct_lbl = os.path.join(label_dir, rel_name)
            rel_sub = os.path.relpath(img_path, img_dir)
            sub_lbl = os.path.join(label_dir, os.path.splitext(rel_sub)[0] + ".txt")

            if os.path.exists(direct_lbl):
                self.label_files.append(direct_lbl)
            elif os.path.exists(sub_lbl):
                self.label_files.append(sub_lbl)
            else:
                self.label_files.append(direct_lbl)

    def __len__(self) -> int:
        return len(self.img_files)

    def load_image(self, index: int) -> np.ndarray:
        """
        Load image with cv2 (BGR).

        Args:
            index: dataset index

        Returns:
            img: np.ndarray (H, W, 3) BGR uint8
        """
        img_path = self.img_files[index]
        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"Failed to load image from {img_path}")
        return img

    def load_labels(self, index: int) -> np.ndarray:
        """
        Load labels from txt (each line: class_id cx cy w h).

        Args:
            index: dataset index

        Returns:
            labels: np.ndarray of shape (N, 5) float32, or (0, 5) if no labels
        """
        if index >= len(self.label_files):
            return np.zeros((0, 5), dtype=np.float32)

        label_path = self.label_files[index]
        if not os.path.exists(label_path):
            return np.zeros((0, 5), dtype=np.float32)

        labels = []
        try:
            with open(label_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    if len(parts) >= 5:
                        cls_id = float(parts[0])
                        cx, cy, w, h = [float(x) for x in parts[1:5]]
                        labels.append([cls_id, cx, cy, w, h])
        except Exception:
            return np.zeros((0, 5), dtype=np.float32)

        if len(labels) == 0:
            return np.zeros((0, 5), dtype=np.float32)
        return np.array(labels, dtype=np.float32).reshape(-1, 5)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, np.ndarray, str, Tuple[int, int]]:
        """
        Load image and labels, apply augmentations and letterbox resize.

        Returns:
            image_tensor: (3, H, W) float32 tensor normalized to [0, 1] RGB
            labels_array: (N, 5) [class_id, cx, cy, w, h] normalized to letterboxed image
            img_path: str, path to image file
            (h0, w0): tuple, original height and width
        """
        img_path = self.img_files[index]

        if self.augment and self.mosaic_prob > 0 and random.random() < self.mosaic_prob and len(self.img_files) >= 4:
            # 4-image mosaic already outputs (img_size, img_size, 3) with normalized labels
            img_letterboxed, labels_array = mosaic_augmentation(self, index, img_size=self.img_size)
            h0, w0 = self.img_size, self.img_size
            img_letterboxed, labels_array = random_perspective(
                img_letterboxed, labels_array,
                degrees=0.0, translate=0.1, scale=0.25, shear=0.0,
            )
            img_letterboxed, labels_array = random_flip_lr(img_letterboxed, labels_array, p=0.5)
            img_letterboxed = random_hsv(img_letterboxed, h_gain=0.015, s_gain=0.7, v_gain=0.4)
        else:
            img = self.load_image(index)
            h0, w0 = img.shape[:2]
            labels = self.load_labels(index)

            # Letterbox resize to img_size x img_size
            img_letterboxed, ratio, (dw, dh) = letterbox(
                img, new_shape=(self.img_size, self.img_size), auto=False, scaleup=True
            )
            h_new, w_new = img_letterboxed.shape[:2]

            # Adjust label coordinates for letterbox transform
            if len(labels) > 0:
                r_w, r_h = ratio
                new_cx = np.clip((labels[:, 1] * w0 * r_w + dw) / w_new, 0.0, 1.0)
                new_cy = np.clip((labels[:, 2] * h0 * r_h + dh) / h_new, 0.0, 1.0)
                new_w = np.clip((labels[:, 3] * w0 * r_w) / w_new, 0.0, 1.0)
                new_h = np.clip((labels[:, 4] * h0 * r_h) / h_new, 0.0, 1.0)
                labels_array = np.column_stack([labels[:, 0], new_cx, new_cy, new_w, new_h]).astype(np.float32)
            else:
                labels_array = np.zeros((0, 5), dtype=np.float32)

            if self.augment:
                img_letterboxed, labels_array = random_perspective(
                    img_letterboxed, labels_array,
                    degrees=0.0, translate=0.1, scale=0.35, shear=0.0,
                )
                img_letterboxed, labels_array = random_flip_lr(img_letterboxed, labels_array, p=0.5)
                img_letterboxed = random_hsv(img_letterboxed, h_gain=0.015, s_gain=0.7, v_gain=0.4)

        # BGR->RGB, HWC->CHW, normalize to [0, 1] float32 tensor
        img_rgb = cv2.cvtColor(img_letterboxed, cv2.COLOR_BGR2RGB)
        image_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).contiguous().float() / 255.0

        return image_tensor, labels_array, img_path, (h0, w0)

    @staticmethod
    def collate_fn(batch):
        """
        Custom collate:
        images: stack into (B, 3, H, W)
        labels: prepend batch index -> each label is (batch_idx, class, cx, cy, w, h)
        Return: images, labels, paths, shapes
        """
        images, labels_list, paths, shapes = zip(*batch)
        images = torch.stack(images, dim=0)

        targets = []
        for i, l in enumerate(labels_list):
            if l is not None and len(l) > 0:
                if isinstance(l, np.ndarray):
                    l_tensor = torch.from_numpy(l).float()
                elif isinstance(l, torch.Tensor):
                    l_tensor = l.float()
                else:
                    l_tensor = torch.tensor(l, dtype=torch.float32)

                batch_idx = torch.full((len(l_tensor), 1), i, dtype=torch.float32)
                targets.append(torch.cat((batch_idx, l_tensor), dim=1))

        if len(targets) > 0:
            labels = torch.cat(targets, dim=0)
        else:
            labels = torch.zeros((0, 6), dtype=torch.float32)

        return images, labels, list(paths), list(shapes)


collate_fn = YOLODataset.collate_fn


def create_dataloader(
    img_dir: str,
    label_dir: Optional[str] = None,
    img_size: int = 640,
    batch_size: int = 16,
    augment: bool = False,
    shuffle: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    """
    Create PyTorch DataLoader for YOLO training or validation.

    Args:
        img_dir: Directory containing images
        label_dir: Directory containing labels (optional, auto-derived if None)
        img_size: Input image dimension
        batch_size: Batch size
        augment: Whether to apply augmentations
        shuffle: Whether to shuffle data
        num_workers: Number of DataLoader worker threads

    Returns:
        DataLoader instance
    """
    dataset = YOLODataset(img_dir, label_dir, img_size, augment)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=YOLODataset.collate_fn,
        drop_last=augment,
    )


# ══════════════════════════════════════════════
# Visualization
# ══════════════════════════════════════════════


class Colors:
    """Vibrant, distinct color palette designed for dark UI themes (stored in BGR for OpenCV)."""

    PALETTE = [
        (245, 165, 66),   # 0: Electric Blue (#42a5f5)
        (200, 229, 0),    # 1: Bright Aqua / Teal (#00e5c8)
        (100, 89, 255),   # 2: Coral Red (#ff5964)
        (46, 196, 255),   # 3: Golden Amber (#ffc42e)
        (25, 128, 255),   # 4: Vibrant Orange (#ff8019)
        (253, 86, 224),   # 5: Electric Magenta (#e056fd)
        (115, 230, 57),   # 6: Neon Green (#39e673)
        (255, 114, 155),  # 7: Vivid Violet (#9b72ff)
        (168, 94, 255),   # 8: Hot Pink (#ff5ea8)
        (253, 218, 38),   # 9: Bright Cyan (#26dafd)
        (50, 240, 178),   # 10: Lime Chartreuse (#b2f032)
        (114, 148, 255),  # 11: Warm Salmon (#ff9472)
    ]

    def __init__(self):
        self.palette = self.PALETTE

    def __call__(self, i: int, bgr: bool = True) -> Tuple[int, int, int]:
        """Return color tuple for index i."""
        color = self.palette[int(i) % len(self.palette)]
        return color if bgr else (color[2], color[1], color[0])

    @classmethod
    def get_color(cls, i: int, bgr: bool = True) -> Tuple[int, int, int]:
        """Return color tuple for index i without instantiating Colors."""
        color = cls.PALETTE[int(i) % len(cls.PALETTE)]
        return color if bgr else (color[2], color[1], color[0])


def _resolve_class_name(class_names: Optional[Union[Dict[int, str], List[str], Tuple[str, ...]]], cls_id: int, prefix: str) -> str:
    """Resolve class ID to human-readable label string."""
    if isinstance(class_names, dict):
        return class_names.get(cls_id, f"{prefix} {cls_id}")
    if isinstance(class_names, (list, tuple)) and 0 <= cls_id < len(class_names):
        return str(class_names[cls_id])
    return f"{prefix} {cls_id}"


def _draw_label_badge(
    img: np.ndarray,
    x1: int,
    y1: int,
    label: str,
    color: Tuple[int, int, int],
    padding_y: int = 4,
) -> None:
    """Draw a filled label tag above (or inside top edge of) a bounding box with contrasting text."""
    (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    tag_h = th + baseline + padding_y
    if y1 >= tag_h:
        tag_y1, tag_y2 = y1 - tag_h, y1
    else:
        tag_y1, tag_y2 = 0, tag_h

    # Choose dark or white text based on perceived luminance of BGR fill color
    b, g, r = color
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    text_color = (17, 17, 27) if luminance > 165 else (255, 255, 255)

    cv2.rectangle(img, (x1, tag_y1), (x1 + tw + 6, tag_y2), color, -1)
    cv2.putText(
        img,
        label,
        (x1 + 3, tag_y2 - baseline - 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        text_color,
        1,
        cv2.LINE_AA,
    )


def draw_boxes(
    image: np.ndarray,
    boxes: Union[np.ndarray, List],
    scores: Optional[Union[np.ndarray, List]] = None,
    class_ids: Optional[Union[np.ndarray, List]] = None,
    class_names: Optional[Union[Dict[int, str], List[str], Tuple[str, ...]]] = None,
    colors: Optional[Colors] = None,
    line_thickness: int = 2,
) -> np.ndarray:
    """Draw bounding boxes with labels and confidence scores on image."""
    if colors is None:
        colors = Colors()
    if boxes is None or len(boxes) == 0:
        return image

    img = image.copy()
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = [int(v) for v in box[:4]]
        cls_id = int(class_ids[i]) if class_ids is not None and len(class_ids) > i else 0
        score = float(scores[i]) if scores is not None and len(scores) > i else None

        color = colors(cls_id, bgr=True)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, line_thickness)

        name = _resolve_class_name(class_names, cls_id, "Class")
        label = f"{name} {score:.2f}" if score is not None else name
        _draw_label_badge(img, x1, y1, label, color, padding_y=4)

    return img


def draw_tracks(
    image: np.ndarray,
    tracks: List[Any],
    class_names: Optional[Union[Dict[int, str], List[str], Tuple[str, ...]]] = None,
    colors: Optional[Colors] = None,
    show_trail: bool = True,
) -> np.ndarray:
    """Draw tracked objects with IDs, trails, and class labels."""
    if colors is None:
        colors = Colors()
    if not tracks:
        return image

    img = image.copy()
    for trk in tracks:
        if isinstance(trk, dict):
            box = trk.get("box", trk.get("bbox", [0, 0, 0, 0]))
            track_id = trk.get("id", trk.get("track_id", 0))
            cls_id = trk.get("class_id", 0)
            score = trk.get("score", trk.get("conf", 1.0))
            trail = trk.get("trail", [])
        else:
            box = getattr(trk, "tlbr", [0, 0, 0, 0])
            track_id = getattr(trk, "track_id", 0)
            cls_id = getattr(trk, "class_id", 0)
            score = getattr(trk, "score", 1.0)
            trail = getattr(trk, "trail", [])

        x1, y1, x2, y2 = [int(v) for v in box[:4]]
        color = colors(cls_id, bgr=True)

        # Draw trail / trajectory
        if show_trail and len(trail) > 1:
            points = np.array(trail, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(img, [points], isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA)

        # Draw box and center point
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        cv2.circle(img, (cx, cy), 4, color, -1)

        # Label tag with track ID
        name = _resolve_class_name(class_names, cls_id, "ID")
        label = f"#{track_id} {name} {score:.2f}"
        _draw_label_badge(img, x1, y1, label, color, padding_y=6)

    return img


def draw_stats_overlay(
    image: np.ndarray,
    stats: Optional[Dict[str, Any]] = None,
    fps: Optional[float] = None,
    position: Tuple[int, int] = (12, 12),
    alpha: float = 0.72,
    title: str = "CONVEYOR MONITOR",
    colors: Optional[Colors] = None,
) -> np.ndarray:
    """
    Draw a semi-transparent dark-theme statistics HUD overlay on the video frame.

    Args:
        image: Input BGR image (H, W, 3)
        stats: Optional dictionary with counting statistics (e.g. total_count,
               in_count, out_count, active_tracks, class_counts)
        fps: Optional frames-per-second value to display
        position: Top-left (x, y) corner of the HUD panel
        alpha: Opacity of the HUD background panel (0.0 to 1.0)
        title: Header text for the HUD panel
        colors: Optional Colors instance for per-class indicator dots

    Returns:
        Image copy with statistics overlay rendered
    """
    if image is None or image.size == 0:
        return image
    if colors is None:
        colors = Colors()

    img = image.copy()
    h, w = img.shape[:2]
    stats = stats or {}

    rows: List[Tuple[str, Tuple[int, int, int], Optional[Tuple[int, int, int]]]] = []
    display_fps = fps if fps is not None else stats.get("fps")
    if display_fps is not None:
        rows.append((f"FPS: {float(display_fps):.1f}", (244, 214, 205), None))

    if "active_tracks" in stats:
        rows.append((f"Active Tracks: {int(stats['active_tracks'])}", (244, 214, 205), None))

    if "total_count" in stats:
        rows.append((f"Total Count: {int(stats['total_count'])}", (115, 230, 57), None))

    if "in_count" in stats or "out_count" in stats:
        in_c = int(stats.get("in_count", 0))
        out_c = int(stats.get("out_count", 0))
        rows.append((f"IN: {in_c}  |  OUT: {out_c}", (200, 229, 0), None))

    class_counts = stats.get("class_counts") or {}
    for idx, (cls_name, val) in enumerate(class_counts.items()):
        dot_color = colors(idx, bgr=True)
        if isinstance(val, dict):
            in_v = int(val.get("in", 0))
            out_v = int(val.get("out", 0))
            tot_v = int(val.get("total", in_v + out_v))
            row_text = f"{cls_name}: {tot_v} ({in_v}/{out_v})"
        else:
            row_text = f"{cls_name}: {int(val)}"
        rows.append((row_text, (230, 220, 210), dot_color))

    line_h = 20
    pad_x, pad_y = 12, 10
    header_h = 26
    panel_w = max(240, max([cv2.getTextSize(r[0], cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0] for r in rows], default=180) + 42)
    panel_h = header_h + len(rows) * line_h + pad_y

    x1 = max(0, int(position[0]))
    y1 = max(0, int(position[1]))
    x2 = min(w - 1, x1 + panel_w)
    y2 = min(h - 1, y1 + panel_h)
    if x2 <= x1 or y2 <= y1:
        return img

    # Semi-transparent dark Catppuccin-style card
    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (37, 24, 24), -1)
    cv2.addWeighted(overlay, float(np.clip(alpha, 0.0, 1.0)), img, 1.0 - float(np.clip(alpha, 0.0, 1.0)), 0, img)
    cv2.rectangle(img, (x1, y1), (x2, y2), (245, 165, 66), 1)

    # Header
    cv2.putText(img, title, (x1 + pad_x, y1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (245, 165, 66), 1, cv2.LINE_AA)
    cv2.line(img, (x1 + 8, y1 + header_h), (x2 - 8, y1 + header_h), (74, 50, 49), 1)

    # Metric rows
    curr_y = y1 + header_h + 16
    for text, text_color, dot_color in rows:
        if curr_y >= y2 - 4:
            break
        text_x = x1 + pad_x
        if dot_color is not None:
            cv2.circle(img, (text_x + 4, curr_y - 4), 4, dot_color, -1, cv2.LINE_AA)
            text_x += 14
        cv2.putText(img, text, (text_x, curr_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, text_color, 1, cv2.LINE_AA)
        curr_y += line_h

    return img


# ══════════════════════════════════════════════
# Metrics
# ══════════════════════════════════════════════


def bbox_iou(
    box1: Union[torch.Tensor, np.ndarray],
    box2: Union[torch.Tensor, np.ndarray],
    xywh: bool = True,
    GIoU: bool = False,
    DIoU: bool = False,
    CIoU: bool = True,
    eps: float = 1e-7,
) -> torch.Tensor:
    """
    Calculate Intersection over Union (IoU) of box1 and box2.
    Supports standard IoU, GIoU, DIoU, and CIoU.

    Args:
        box1 (torch.Tensor): Shape (..., 4)
        box2 (torch.Tensor): Shape (..., 4)
        xywh (bool): True if boxes are (x, y, w, h), False if (x1, y1, x2, y2)
        GIoU (bool): Compute Generalized IoU
        DIoU (bool): Compute Distance IoU
        CIoU (bool): Compute Complete IoU (default)
        eps (float): Small epsilon to prevent division by zero

    Returns:
        iou (torch.Tensor): IoU values, shape (...,)
    """
    if isinstance(box1, np.ndarray):
        box1 = torch.from_numpy(box1)
    if isinstance(box2, np.ndarray):
        box2 = torch.from_numpy(box2)

    box1 = box1.float()
    box2 = box2.float()

    if xywh:  # transform from (x, y, w, h) to (x1, y1, x2, y2)
        b1_x1, b1_x2 = box1[..., 0] - box1[..., 2] / 2, box1[..., 0] + box1[..., 2] / 2
        b1_y1, b1_y2 = box1[..., 1] - box1[..., 3] / 2, box1[..., 1] + box1[..., 3] / 2
        b2_x1, b2_x2 = box2[..., 0] - box2[..., 2] / 2, box2[..., 0] + box2[..., 2] / 2
        b2_y1, b2_y2 = box2[..., 1] - box2[..., 3] / 2, box2[..., 1] + box2[..., 3] / 2
        w1, h1 = box1[..., 2], box1[..., 3]
        w2, h2 = box2[..., 2], box2[..., 3]
    else:  # (x1, y1, x2, y2)
        b1_x1, b1_y1, b1_x2, b1_y2 = box1[..., 0], box1[..., 1], box1[..., 2], box1[..., 3]
        b2_x1, b2_y1, b2_x2, b2_y2 = box2[..., 0], box2[..., 1], box2[..., 2], box2[..., 3]
        w1, h1 = (b1_x2 - b1_x1).clamp(min=0), (b1_y2 - b1_y1).clamp(min=0)
        w2, h2 = (b2_x2 - b2_x1).clamp(min=0), (b2_y2 - b2_y1).clamp(min=0)

    # Intersection area
    inter_w = (torch.min(b1_x2, b2_x2) - torch.max(b1_x1, b2_x1)).clamp(min=0)
    inter_h = (torch.min(b1_y2, b2_y2) - torch.max(b1_y1, b2_y1)).clamp(min=0)
    inter = inter_w * inter_h

    # Union area
    union = w1 * h1 + w2 * h2 - inter + eps
    iou = inter / union

    if CIoU or DIoU or GIoU:
        # Smallest enclosing convex box
        cw = torch.max(b1_x2, b2_x2) - torch.min(b1_x1, b2_x1)
        ch = torch.max(b1_y2, b2_y2) - torch.min(b1_y1, b2_y1)

        if CIoU or DIoU:
            c2 = cw ** 2 + ch ** 2 + eps
            rho2 = ((b2_x1 + b2_x2 - b1_x1 - b1_x2) ** 2 + (b2_y1 + b2_y2 - b1_y1 - b1_y2) ** 2) / 4

            if CIoU:
                v = (4 / (math.pi ** 2)) * torch.pow(torch.atan(w2 / (h2 + eps)) - torch.atan(w1 / (h1 + eps)), 2)
                with torch.no_grad():
                    alpha = v / (v - iou + (1 + eps))
                return iou - (rho2 / c2 + v * alpha)
            return iou - rho2 / c2  # DIoU

        c_area = cw * ch + eps
        return iou - (c_area - union) / c_area  # GIoU

    return iou


def compute_ap(recall, precision) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Compute the Average Precision (AP) from the Precision-Recall curve
    using the continuous 101-point interpolation method (COCO style).

    Args:
        recall (np.ndarray or list): Recall values
        precision (np.ndarray or list): Precision values

    Returns:
        ap (float): Average Precision
        mpre (np.ndarray): Monotonically decreasing precision envelope
        mrec (np.ndarray): Padded recall array
    """
    if isinstance(recall, torch.Tensor):
        recall = recall.cpu().numpy()
    if isinstance(precision, torch.Tensor):
        precision = precision.cpu().numpy()

    recall = np.asarray(recall)
    precision = np.asarray(precision)

    # Append sentinel values at beginning and end
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))

    # Compute the precision envelope (monotonically decreasing)
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))

    # 101-point interpolation (COCO standard)
    x = np.linspace(0, 1, 101)
    trapz_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
    ap = float(trapz_fn(np.interp(x, mrec, mpre), x))
    return ap, mpre, mrec


def ap_per_class(tp, conf, pred_cls, target_cls, eps: float = 1e-16):
    """
    Compute Precision, Recall, AP@0.5, AP@0.5:0.95 per class.

    Args:
        tp (np.ndarray or torch.Tensor): True Positives matrix of shape (N, 10)
                                         or (N,) bool/float array.
        conf (np.ndarray or torch.Tensor): Confidence scores of shape (N,).
        pred_cls (np.ndarray or torch.Tensor): Predicted class labels of shape (N,).
        target_cls (np.ndarray or torch.Tensor): Ground truth class labels of shape (M,).
        eps (float): Small epsilon to prevent division by zero.

    Returns:
        precision (np.ndarray): Precision per class, shape (nc,)
        recall (np.ndarray): Recall per class, shape (nc,)
        ap50 (np.ndarray): AP@0.5 per class, shape (nc,)
        ap50_95 (np.ndarray): AP@0.5:0.95 per class, shape (nc,)
        unique_classes (np.ndarray): Unique class IDs present in target_cls, shape (nc,)
    """
    if isinstance(tp, torch.Tensor):
        tp = tp.cpu().numpy()
    if isinstance(conf, torch.Tensor):
        conf = conf.cpu().numpy()
    if isinstance(pred_cls, torch.Tensor):
        pred_cls = pred_cls.cpu().numpy()
    if isinstance(target_cls, torch.Tensor):
        target_cls = target_cls.cpu().numpy()

    tp = np.asarray(tp).astype(np.float64)
    conf = np.asarray(conf)
    pred_cls = np.asarray(pred_cls)
    target_cls = np.asarray(target_cls)

    if tp.ndim == 1:
        tp = tp[:, None]

    # Sort predictions by confidence in descending order
    if len(conf) > 0:
        sort_idx = np.argsort(-conf)
        tp = tp[sort_idx]
        conf = conf[sort_idx]
        pred_cls = pred_cls[sort_idx]

    # Find unique ground truth classes
    unique_classes, nt = np.unique(target_cls, return_counts=True)
    nc = len(unique_classes)

    if nc == 0:
        return (
            np.zeros(0, dtype=np.float32),
            np.zeros(0, dtype=np.float32),
            np.zeros(0, dtype=np.float32),
            np.zeros(0, dtype=np.float32),
            np.array([], dtype=int),
        )

    precision = np.zeros(nc, dtype=np.float32)
    recall = np.zeros(nc, dtype=np.float32)
    ap = np.zeros((nc, tp.shape[1]), dtype=np.float32)

    for ci, c in enumerate(unique_classes):
        i = pred_cls == c
        nl = nt[ci]  # number of ground truth labels of class c
        np_preds = i.sum()  # number of predictions of class c

        if np_preds == 0 or nl == 0:
            continue

        # Cumulative False Positives and True Positives
        fpc = (1 - tp[i]).cumsum(0)
        tpc = tp[i].cumsum(0)

        # Recall and Precision curves
        recall_curve = tpc / (nl + eps)
        precision_curve = tpc / (tpc + fpc)

        # Precision and recall at F1-maximizing point on IoU=0.5 curve
        p_50 = precision_curve[:, 0]
        r_50 = recall_curve[:, 0]
        f1_50 = 2.0 * p_50 * r_50 / (p_50 + r_50 + eps)
        best_i = int(np.argmax(f1_50))
        recall[ci] = r_50[best_i]
        precision[ci] = p_50[best_i]

        # Compute AP for each IoU threshold
        for j in range(tp.shape[1]):
            ap[ci, j], _, _ = compute_ap(recall_curve[:, j], precision_curve[:, j])

    ap50 = ap[:, 0]
    ap50_95 = ap.mean(axis=1)

    return precision, recall, ap50, ap50_95, unique_classes


class ConfusionMatrix:
    """
    Confusion Matrix for YOLO object detection.
    Computes true vs predicted class matrix including background class for false positives/negatives.
    """

    def __init__(self, nc: int, conf: float = 0.25, iou_thres: float = 0.45):
        """
        Args:
            nc (int): Number of target classes.
            conf (float): Confidence threshold for predictions.
            iou_thres (float): IoU threshold for matching prediction to target.
        """
        self.nc = nc
        self.conf = conf
        self.iou_thres = iou_thres
        # Shape: (nc + 1, nc + 1) -> last index represents background
        self._matrix = np.zeros((nc + 1, nc + 1), dtype=np.float64)

    @property
    def matrix(self) -> np.ndarray:
        """Property returning the confusion matrix array."""
        return self._matrix

    @matrix.setter
    def matrix(self, val: np.ndarray) -> None:
        self._matrix = val

    def reset(self) -> None:
        """Reset the confusion matrix to zeros."""
        self._matrix = np.zeros((self.nc + 1, self.nc + 1), dtype=np.float64)

    def process_batch(self, detections, labels) -> None:
        """
        Update confusion matrix with a batch of predictions and ground-truth labels for one image.

        Args:
            detections (torch.Tensor or np.ndarray): Shape (N, 6) -> [x1, y1, x2, y2, conf, class_id]
            labels (torch.Tensor or np.ndarray): Shape (M, 5) -> [class_id, x1, y1, x2, y2]
        """
        if isinstance(detections, torch.Tensor):
            detections = detections.detach().cpu().numpy()
        if isinstance(labels, torch.Tensor):
            labels = labels.detach().cpu().numpy()

        detections = np.zeros((0, 6), dtype=np.float32) if detections is None else np.asarray(detections)
        labels = np.zeros((0, 5), dtype=np.float32) if labels is None else np.asarray(labels)

        # Filter detections by confidence
        if len(detections) > 0:
            detections = detections[detections[:, 4] > self.conf]

        num_dets = len(detections)
        num_labels = len(labels)

        if num_dets == 0 and num_labels == 0:
            return

        if num_dets == 0 and num_labels > 0:
            for c in labels[:, 0].astype(int):
                if 0 <= c < self.nc:
                    self._matrix[c, self.nc] += 1
            return

        if num_dets > 0 and num_labels == 0:
            for c in detections[:, 5].astype(int):
                if 0 <= c < self.nc:
                    self._matrix[self.nc, c] += 1
            return

        gt_classes = labels[:, 0].astype(int)
        det_classes = detections[:, 5].astype(int)
        gt_boxes = labels[:, 1:5]
        det_boxes = detections[:, :4]

        # Pairwise IoU: shape (num_labels, num_dets)
        ious = box_iou(gt_boxes, det_boxes)

        # Match detections to labels greedily by descending IoU
        matches = [
            (i, j, ious[i, j])
            for i in range(num_labels)
            for j in range(num_dets)
            if ious[i, j] >= self.iou_thres
        ]

        matched_gt = set()
        matched_det = set()

        if len(matches) > 0:
            matches.sort(key=lambda x: x[2], reverse=True)
            for gt_idx, det_idx, _ in matches:
                if gt_idx not in matched_gt and det_idx not in matched_det:
                    matched_gt.add(gt_idx)
                    matched_det.add(det_idx)
                    gt_c = gt_classes[gt_idx]
                    det_c = det_classes[det_idx]
                    if 0 <= gt_c < self.nc and 0 <= det_c < self.nc:
                        self._matrix[gt_c, det_c] += 1

        # Unmatched ground truths -> False Negatives (pred = background)
        for gt_idx in range(num_labels):
            if gt_idx not in matched_gt:
                gt_c = gt_classes[gt_idx]
                if 0 <= gt_c < self.nc:
                    self._matrix[gt_c, self.nc] += 1

        # Unmatched detections -> False Positives (true = background)
        for det_idx in range(num_dets):
            if det_idx not in matched_det:
                det_c = det_classes[det_idx]
                if 0 <= det_c < self.nc:
                    self._matrix[self.nc, det_c] += 1

    def plot(self, save_dir: str = "", names=(), normalize: bool = True) -> str:
        """
        Plot and save the confusion matrix.

        Args:
            save_dir (str): Directory where the plot image will be saved.
            names (list or tuple or dict): Names of the classes.
            normalize (bool): If True, normalize rows by total true samples.
        """
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        matrix = self._matrix.copy()
        if normalize:
            row_sums = matrix.sum(axis=1, keepdims=True)
            matrix = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums != 0)

        if isinstance(names, dict):
            names = [names[i] for i in sorted(names.keys())]
        else:
            names = list(names)

        if len(names) < self.nc:
            names = names + [f"Class {i}" for i in range(len(names), self.nc)]
        class_labels = names[: self.nc] + ["background"]

        fig, ax = plt.subplots(figsize=(max(8, self.nc + 2), max(6, self.nc + 1)), dpi=200)
        cax = ax.imshow(matrix, cmap="Blues", interpolation="nearest")
        fig.colorbar(cax, ax=ax, fraction=0.046, pad=0.04)

        tick_marks = np.arange(len(class_labels))
        ax.set_xticks(tick_marks)
        ax.set_xticklabels(class_labels, rotation=45, ha="right", fontsize=9)
        ax.set_yticks(tick_marks)
        ax.set_yticklabels(class_labels, fontsize=9)

        thresh = matrix.max() / 2.0 if matrix.max() > 0 else 0.5
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                val = matrix[i, j]
                color = "white" if val > thresh else "black"
                text = f"{val:.2f}" if normalize else f"{int(val)}"
                ax.text(j, i, text, ha="center", va="center", color=color, fontsize=8)

        ax.set_title("Confusion Matrix", fontsize=14, pad=15)
        ax.set_xlabel("Predicted Label", fontsize=11, labelpad=10)
        ax.set_ylabel("True Label", fontsize=11, labelpad=10)
        plt.tight_layout()

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, "confusion_matrix.png") if save_dir else "confusion_matrix.png"
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return save_path


__all__ = [
    # Data Augmentation
    "letterbox",
    "random_hsv",
    "random_flip_lr",
    "random_perspective",
    "mosaic_augmentation",
    "mosaic",
    # Box Operations & NMS
    "xywh2xyxy",
    "xyxy2xywh",
    "clip_boxes",
    "scale_boxes",
    "box_iou",
    "non_max_suppression",
    # Dataset & DataLoader
    "YOLODataset",
    "collate_fn",
    "create_dataloader",
    # Visualization
    "Colors",
    "draw_boxes",
    "draw_tracks",
    "draw_stats_overlay",
    # Metrics
    "bbox_iou",
    "compute_ap",
    "ap_per_class",
    "ConfusionMatrix",
]
