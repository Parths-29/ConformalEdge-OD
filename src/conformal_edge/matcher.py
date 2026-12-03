"""One-to-one IoU matching with threshold-aware maximum-cardinality assignment."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def boxes_array(boxes) -> np.ndarray:
    result = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if not np.isfinite(result).all() or np.any(result[:, 2:] < result[:, :2]):
        raise ValueError("Boxes must be finite xyxy with nonnegative dimensions")
    return result


def area(boxes) -> np.ndarray:
    boxes = boxes_array(boxes)
    return np.prod(np.maximum(boxes[:, 2:] - boxes[:, :2], 0), axis=1)


def overlaps(predictions, targets) -> tuple[np.ndarray, np.ndarray]:
    predictions, targets = boxes_array(predictions), boxes_array(targets)
    lower = np.maximum(predictions[:, None, :2], targets[None, :, :2])
    upper = np.minimum(predictions[:, None, 2:], targets[None, :, 2:])
    intersection = np.prod(np.maximum(upper - lower, 0), axis=2)
    gt_area = area(targets)[None, :]
    union = area(predictions)[:, None] + gt_area - intersection
    iou = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
    ioa = np.divide(intersection, gt_area, out=np.zeros_like(intersection), where=gt_area > 0)
    return iou, ioa


def match_boxes(predictions, targets, pred_classes=None, gt_classes=None, threshold=0.5):
    if not 0 < threshold <= 1:
        raise ValueError("IoU threshold must be in (0, 1]")
    iou, _ = overlaps(predictions, targets)
    if not iou.size:
        return np.empty((0, 2), dtype=int)
    valid = iou >= threshold
    if (pred_classes is None) != (gt_classes is None):
        raise ValueError("Provide both class arrays or neither")
    if pred_classes is not None:
        valid &= np.asarray(pred_classes)[:, None] == np.asarray(gt_classes)[None, :]
    # Maximizing valid-match count takes priority over aggregate IoU.
    cost = np.where(valid, -(min(iou.shape) + 1) - iou, 0.0)
    rows, cols = linear_sum_assignment(cost)
    keep = valid[rows, cols]
    return np.column_stack((rows[keep], cols[keep]))
