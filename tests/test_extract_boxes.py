import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from hq_det.coco_utils import extract_boxes


class ExtractBoxesTest(unittest.TestCase):
    def test_nested_images_with_same_basename_produce_distinct_flat_crops(self):
        with TemporaryDirectory() as folder:
            source = Path(folder) / "train"
            output = Path(folder) / "foreground"
            names = ["left/part.png", "right/part.png", "flat.png"]
            intensities = [24, 128, 220]
            images = []
            annotations = []
            for index, (name, intensity) in enumerate(zip(names, intensities)):
                image = source / name
                image.parent.mkdir(parents=True, exist_ok=True)
                self.assertTrue(cv2.imwrite(str(image), np.full((8, 8, 3), intensity, np.uint8)))
                images.append({"id": index, "file_name": name})
                annotations.append({"image_id": index, "category_id": 7, "bbox": [1, 1, 4, 3]})
            (source / "_annotations.coco.json").write_text(
                json.dumps({"images": images, "annotations": annotations})
            )

            extract_boxes(str(source), str(output))

            expected = ["part_0_7.jpg", "part_1_7.jpg", "flat_2_7.jpg"]
            self.assertEqual({file.name for file in output.iterdir()}, set(expected))
            for name, intensity in zip(expected, intensities):
                crop = cv2.imread(str(output / name))
                self.assertEqual(crop.shape, (3, 4, 3))
                self.assertTrue(np.all(crop == intensity))
