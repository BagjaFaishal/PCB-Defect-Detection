import unittest
from io import BytesIO
from zipfile import ZipFile

from PIL import Image

from utils.batch import batch_archive, batch_tables, inspect_batch
from test_detection import FakeModel


def raw_png():
    buffer = BytesIO()
    Image.new("RGB", (30, 20), (50, 50, 50)).save(buffer, "PNG")
    return buffer.getvalue()


class BatchTests(unittest.TestCase):
    def test_batch_with_failure_and_duplicate_names(self):
        data = raw_png()
        callbacks = []
        items = inspect_batch(
            FakeModel(), [("sample.png", data), ("sample.png", data), ("bad.jpg", b"???")],
            0.25, 0.7, "cpu", progress=lambda i, n: callbacks.append((i, n))
        )
        summary, details = batch_tables(items)
        self.assertEqual(len(summary), 3)
        self.assertEqual(len(details), 2)
        self.assertEqual(summary["Status"].tolist(), ["Detected", "Detected", "Error"])
        self.assertEqual(callbacks[-1], (3, 3))
        self.assertEqual(items[0].inspection.annotated.size, (30, 20))
        with ZipFile(BytesIO(batch_archive(items, 0.25, 0.7, "cpu"))) as archive:
            self.assertIsNone(archive.testzip())
            self.assertIn("summary.csv", archive.namelist())
            self.assertIn("detections.csv", archive.namelist())
            self.assertIn("annotated/01_sample_detected.png", archive.namelist())
            self.assertIn("annotated/02_sample_detected.png", archive.namelist())

    def test_empty_detection_table(self):
        items = inspect_batch(FakeModel(empty=True), [("ok.png", raw_png())], 0.25, 0.7, "cpu")
        summary, details = batch_tables(items)
        self.assertEqual(summary.iloc[0]["Status"], "No detection")
        self.assertEqual(summary.iloc[0]["Objects"], 0)
        self.assertTrue(details.empty)
        self.assertIn("Filename", details.columns)

    def test_count_limit(self):
        with self.assertRaises(ValueError):
            inspect_batch(FakeModel(), [("a.png", raw_png())] * 21, 0.25, 0.7, "cpu")


if __name__ == "__main__":
    unittest.main()
