import unittest
from io import BytesIO

import numpy as np
from PIL import Image

from utils.detection import decode_image, image_png, inspect_image, report_csv


class FakeTensor:
    def __init__(self, data):
        self.data = data

    def cpu(self):
        return self

    def tolist(self):
        return self.data


class FakeBoxes:
    def __init__(self, empty):
        self.xyxy = FakeTensor([] if empty else [[1, 2, 10, 20]])
        self.conf = FakeTensor([] if empty else [0.876])
        self.cls = FakeTensor([] if empty else [1])

    def __len__(self):
        return len(self.conf.data)


class FakeResult:
    def __init__(self, empty):
        self.boxes = FakeBoxes(empty)
        self.names = {1: "missing_copper"}
        self.speed = {"inference": 2.5}

    def plot(self):
        return np.array([[[0, 0, 255]]], dtype=np.uint8)


class FakeModel:
    def __init__(self, empty=False):
        self.empty = empty

    def predict(self, **kwargs):
        assert kwargs["imgsz"] == 640
        return [FakeResult(self.empty)]


class TestDetection(unittest.TestCase):
    def test_decode_image(self):
        source = Image.new("RGBA", (30, 20))
        buffer = BytesIO()
        source.save(buffer, format="PNG")
        decoded = decode_image(buffer.getvalue())
        self.assertEqual(decoded.mode, "RGB")
        self.assertEqual(decoded.size, (30, 20))

    def test_inspection(self):
        image = Image.new("RGB", (30, 20))
        result = inspect_image(FakeModel(), image, 0.25, 0.7, "cpu")
        self.assertEqual(result.detections.iloc[0]["Kelas"], "missing_copper")
        self.assertEqual(result.detections.iloc[0]["Confidence (%)"], 87.6)
        self.assertEqual(result.annotated.getpixel((0, 0)), (255, 0, 0))
        self.assertIn(b"missing_copper", report_csv(result))
        self.assertTrue(image_png(result.annotated).startswith(b"\x89PNG"))

    def test_empty_detections(self):
        image = Image.new("RGB", (10, 10))
        result = inspect_image(FakeModel(empty=True), image, .25, .7, "cpu")
        self.assertTrue(result.detections.empty)
        self.assertIn("Kelas", result.detections.columns)
        self.assertIn(b"Confidence", report_csv(result))


if __name__ == "__main__":
    unittest.main()
