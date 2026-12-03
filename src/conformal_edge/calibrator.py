"""Split-conformal outward localization with a finite-sample order statistic.

The primary scalar score maximizes all four directional errors. Image-block calibration
then maximizes over matched boxes per image, avoiding treating boxes in one image as IID.
"""

import math
from dataclasses import dataclass

import numpy as np

from conformal_edge.matcher import boxes_array


def nonconformity(predictions, targets, method="additive") -> np.ndarray:
    predictions, targets = boxes_array(predictions), boxes_array(targets)
    if len(predictions) != len(targets):
        raise ValueError("Score inputs must be matched one-to-one")
    errors = np.column_stack(
        (predictions[:, :2] - targets[:, :2], targets[:, 2:] - predictions[:, 2:])
    )
    if method == "multiplicative":
        scale = predictions[:, 2:] - predictions[:, :2]
        if np.any(scale <= 0):
            raise ValueError("Multiplicative scores need positive predicted box dimensions")
        errors /= np.tile(scale, (1, 2))
    elif method != "additive":
        raise ValueError("Unknown conformal method")
    return np.maximum(errors.max(axis=1), 0)


def finite_quantile(scores, alpha: float) -> float:
    values = np.asarray(scores, dtype=float).reshape(-1)
    if not 0 < alpha < 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Need finite calibration scores and alpha in (0,1)")
    rank = math.ceil((len(values) + 1) * (1 - alpha))
    if rank > len(values):
        return float("inf")
    return float(np.partition(values, rank - 1)[rank - 1])


@dataclass
class BoxCalibrator:
    method: str = "additive"
    unit: str = "image"
    scores: np.ndarray | None = None

    def fit(self, predictions, targets, image_ids=None):
        values = nonconformity(predictions, targets, self.method)
        if self.unit == "image":
            if image_ids is None or len(image_ids) != len(values):
                raise ValueError("Image-block calibration needs one image ID per matched box")
            ids = np.asarray(image_ids)
            values = np.array([values[ids == i].max() for i in np.unique(ids)])
        elif self.unit != "box":
            raise ValueError("Calibration unit must be image or box")
        if not len(values):
            raise ValueError("No matched calibration observations")
        self.scores = values
        return self

    def quantile(self, alpha: float) -> float:
        if self.scores is None:
            raise RuntimeError("Fit calibration scores first")
        return finite_quantile(self.scores, alpha)

    def predict(self, predictions, alpha: float, image_sizes=None):
        return inflate(predictions, self.quantile(alpha), self.method, image_sizes)


def inflate(predictions, margin: float, method: str, image_sizes=None) -> np.ndarray:
    boxes = boxes_array(predictions).copy()
    if margin < 0 or np.isnan(margin):
        raise ValueError("Outward margin must be nonnegative")
    if method == "additive":
        delta = np.full_like(boxes, margin)
    elif method == "multiplicative":
        scale = boxes[:, 2:] - boxes[:, :2]
        if np.any(scale <= 0):
            raise ValueError("Multiplicative inflation needs positive dimensions")
        delta = np.tile(scale, (1, 2)) * margin
    else:
        raise ValueError("Unknown conformal method")
    boxes += delta * [-1, -1, 1, 1]
    if image_sizes is not None:
        sizes = np.asarray(image_sizes, dtype=float)
        if sizes.ndim == 1:
            sizes = np.tile(sizes, (len(boxes), 1))
        bounds = np.tile(sizes, (1, 2))
        boxes = np.minimum(np.maximum(boxes, 0), bounds)
    return boxes


def contains(predictions, targets, tolerance=1e-7) -> np.ndarray:
    predictions, targets = boxes_array(predictions), boxes_array(targets)
    return np.all(predictions[:, :2] <= targets[:, :2] + tolerance, axis=1) & np.all(
        predictions[:, 2:] >= targets[:, 2:] - tolerance, axis=1
    )
