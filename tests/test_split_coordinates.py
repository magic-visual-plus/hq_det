import unittest

import cv2
import numpy as np

from hq_det.common import PredictionResult
from hq_det.split_utils import predict_split


class ResizingDetector:
    def predict(self, imgs, bgr, confidence):
        height, width = imgs[0].shape[:2]
        imgs[0] = cv2.resize(imgs[0], (width // 2, height // 2))
        # The detector returns coordinates in the supplied crop, as HQDINO does.
        return [PredictionResult(
            bboxes=np.array([[0, 0, width, height]], dtype=np.float32),
            cls=np.array([0]),
            scores=np.array([1.0]),
        )]


class SplitCoordinatesTest(unittest.TestCase):
    def test_single_view_maps_back_to_full_image_once(self):
        for width in (80, 120):
            for add_global in (False, True):
                with self.subTest(width=width, add_global=add_global):
                    height = width // 2
                    img = np.zeros((height, width, 3), dtype=np.uint8)
                    result = predict_split(
                        ResizingDetector(), img, 0.25, stride=100, shift=0,
                        max_split=100, add_global=add_global,
                    )
                    np.testing.assert_allclose(result.bboxes, [[0, 0, width, height]])
