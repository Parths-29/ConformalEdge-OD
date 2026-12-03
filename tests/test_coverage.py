import numpy as np
import pytest

from conformal_edge.calibrator import (
    BoxCalibrator,
    contains,
    finite_quantile,
    inflate,
    nonconformity,
)
from conformal_edge.matcher import match_boxes
from conformal_edge.metrics import coco_map50, conformal_map


def test_finite_sample_order_statistic_and_small_sample_infinity():
    assert finite_quantile(np.arange(1, 10), 0.2) == 8
    assert np.isinf(finite_quantile(np.arange(1, 10), 0.01))
    for scores, alpha in (([], 0.1), ([np.nan], 0.1), ([1], 1)):
        with pytest.raises(ValueError):
            finite_quantile(scores, alpha)


@pytest.mark.parametrize("method", ["additive", "multiplicative"])
@pytest.mark.parametrize("alpha", [0.1, 0.2, 0.3])
def test_synthetic_exchangeable_image_block_coverage(method, alpha):
    rng = np.random.default_rng(42)
    n_cal, n_test, boxes_per_image = 1000, 5000, 3
    prediction = np.tile([20.0, 20.0, 40.0, 40.0], ((n_cal + n_test) * boxes_per_image, 1))
    # One image-level noise variable shared across its boxes creates within-image dependence.
    noise = np.repeat(rng.uniform(0, 2, n_cal + n_test), boxes_per_image)
    target = prediction + noise[:, None] * [-1, -1, 1, 1]
    cut = n_cal * boxes_per_image
    calibrator = BoxCalibrator(method, "image").fit(
        prediction[:cut], target[:cut], np.repeat(np.arange(n_cal), boxes_per_image)
    )
    adjusted = calibrator.predict(prediction[cut:], alpha)
    covered = contains(adjusted, target[cut:]).reshape(n_test, boxes_per_image).all(axis=1)
    assert abs(covered.mean() - (1 - alpha)) < 0.035
    assert len(calibrator.scores) == n_cal


@pytest.mark.parametrize("method", ["additive", "multiplicative"])
def test_outward_box_invariants_and_monotone_alpha(method):
    prediction = np.array([[10, 10, 20, 20], [30, 40, 50, 70]], dtype=float)
    truth = prediction + [-2, -3, 2, 3]
    cal = BoxCalibrator(method, "box").fit(prediction, truth)
    adjusted = inflate(prediction, 0.5, method)
    assert contains(adjusted, prediction).all()
    assert np.all(adjusted[:, 2:] > adjusted[:, :2])
    bounded = inflate(prediction, float("inf"), method, [100, 100])
    np.testing.assert_array_equal(bounded, [[0, 0, 100, 100], [0, 0, 100, 100]])
    assert cal.quantile(0.1) >= cal.quantile(0.3)


def test_directional_scores_and_class_aware_hungarian():
    p = np.array([[10, 10, 20, 20], [50, 50, 70, 70]])
    g = np.array([[8, 9, 22, 21], [51, 51, 69, 69]])
    np.testing.assert_allclose(nonconformity(p, g), [2, 0])
    np.testing.assert_allclose(nonconformity(p, g, "multiplicative"), [0.2, 0])
    pairs = match_boxes(p, g, [1, 2], [1, 2], 0.5)
    assert pairs.tolist() == [[0, 0], [1, 1]]
    assert match_boxes(p, g, [2, 1], [1, 2], 0.5).shape == (0, 2)
    assert match_boxes([], g).shape == (0, 2)


def test_threshold_matching_prioritizes_valid_cardinality():
    # The diagonal has greater total IoU but its second edge is below threshold.
    p = [[0, 0, 10, 10], [3, 0, 13, 10]]
    g = [[0, 0, 10, 10], [-3, 0, 7, 10]]
    assert match_boxes(p, g, threshold=0.5).tolist() == [[0, 1], [1, 0]]


def test_cmap_requires_iou_and_full_containment_and_counts_misses():
    targets = {1: {"boxes": np.array([[0.0, 0.0, 10.0, 10.0]]), "classes": np.array([3])}}
    record = {"image_id": 1, "boxes": [[1, 1, 10, 10]], "scores": [0.9], "mapped_classes": [3]}
    assert conformal_map([record], targets, [3], require_containment=False) == 1
    assert conformal_map([record], targets, [3]) == 0
    record["boxes"] = [[0, 0, 10, 10]]
    assert conformal_map([record], targets, [3]) == 1
    record["boxes"] = [[-100, -100, 100, 100]]
    assert conformal_map([record], targets, [3]) == 0
    record["boxes"], record["scores"], record["mapped_classes"] = [], [], []
    assert conformal_map([record], targets, [3]) == 0


def test_plain_ap_agrees_with_official_coco_evaluator():
    targets = {
        1: {
            "boxes": np.array([[0.0, 0.0, 10.0, 10.0], [20, 20, 30, 30]]),
            "classes": np.array([3, 3]),
        }
    }
    record = {
        "image_id": 1,
        "boxes": [[0, 0, 10, 10], [50, 50, 60, 60]],
        "scores": [0.9, 0.8],
        "mapped_classes": [3, 3],
    }
    truth = {
        "images": [{"id": 1, "width": 100, "height": 100}],
        "categories": [{"id": 3, "name": "car"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 3, "bbox": [0, 0, 10, 10]},
            {"id": 2, "image_id": 1, "category_id": 3, "bbox": [20, 20, 10, 10]},
        ],
    }
    expected = coco_map50([record], truth, [3])["map50"]
    actual = conformal_map([record], targets, [3], require_containment=False)
    assert actual == pytest.approx(expected)
