import numpy as np

from conformal_edge.detector import decode, preprocess


def test_letterbox_roundtrip_and_class_aware_nms():
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    tensor, transform = preprocess(image, 640)
    assert tensor.shape == (1, 3, 640, 640)
    assert tensor.dtype == np.float32
    # Two identical boxes of the same class, plus an identical box of another class.
    output = np.zeros((1, 84, 3), dtype=np.float32)
    output[0, :4, :] = np.array(
        [[320, 320, 320], [320, 320, 320], [320, 320, 320], [160, 160, 160]]
    )
    output[0, 6, :2] = [0.9, 0.8]
    output[0, 9, 2] = 0.7
    config = {"ap_confidence": 0.001, "nms_iou": 0.7, "max_detections": 300}
    boxes, scores, classes = decode(output, transform, config)
    np.testing.assert_allclose(boxes, [[50, 25, 150, 75], [50, 25, 150, 75]])
    np.testing.assert_allclose(scores, [0.9, 0.7])
    np.testing.assert_array_equal(classes, [2, 5])


def test_empty_detections_keep_array_shapes():
    config = {"ap_confidence": 0.001, "nms_iou": 0.7, "max_detections": 300}
    boxes, scores, classes = decode(np.zeros((1, 84, 4)), (1, 0, 0, 10, 10), config)
    assert boxes.shape == (0, 4)
    assert scores.shape == classes.shape == (0,)
