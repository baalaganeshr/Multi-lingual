"""Non-maximum suppression helpers."""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

BBox = Tuple[float, float, float, float]


def _iou(box: BBox, boxes: np.ndarray) -> np.ndarray:
    x, y, w, h = box
    xa = np.maximum(x, boxes[:, 0])
    ya = np.maximum(y, boxes[:, 1])
    xb = np.minimum(x + w, boxes[:, 0] + boxes[:, 2])
    yb = np.minimum(y + h, boxes[:, 1] + boxes[:, 3])

    inter_w = np.maximum(0.0, xb - xa)
    inter_h = np.maximum(0.0, yb - ya)
    inter_area = inter_w * inter_h

    box_area = w * h
    boxes_area = boxes[:, 2] * boxes[:, 3]

    union = box_area + boxes_area - inter_area
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0, inter_area / union, 0.0)
    return iou


def non_max_suppression(boxes: Sequence[BBox], scores: Sequence[float], threshold: float = 0.4) -> List[int]:
    """Return indices of boxes to keep after NMS."""
    if len(boxes) == 0:
        return []

    boxes_np = np.array(boxes, dtype=np.float32)
    scores_np = np.array(scores, dtype=np.float32)
    order = scores_np.argsort()[::-1]

    keep: List[int] = []
    suppressed = np.zeros(len(boxes_np), dtype=bool)

    for idx in order:
        if suppressed[idx]:
            continue
        keep.append(idx)
        ious = _iou(tuple(boxes_np[idx]), boxes_np)
        suppressed = suppressed | (ious > threshold)
        suppressed[idx] = False  # Always keep the current box.
    return keep


def nms_by_class(detections: List[dict], threshold: float = 0.4) -> List[dict]:
    """Apply NMS separately for each category."""
    filtered: List[dict] = []
    for category in sorted({det["category_id"] for det in detections}):
        per_class = [det for det in detections if det["category_id"] == category]
        boxes = [det["bbox"] for det in per_class]
        scores = [det.get("score", 1.0) for det in per_class]
        keep_indices = non_max_suppression(boxes, scores, threshold)
        for idx in keep_indices:
            filtered.append(per_class[idx])
    return filtered


__all__ = ["non_max_suppression", "nms_by_class"]
