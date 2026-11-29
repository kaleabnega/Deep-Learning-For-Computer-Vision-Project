import tempfile
import unittest
from pathlib import Path

from fire_project.detector import _model_reference


class DetectorTests(unittest.TestCase):
    def test_downloadable_weights_use_writable_output(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "run"
            reference = Path(_model_reference("yolo11s.pt", output))

            self.assertEqual(reference, output / "pretrained" / "yolo11s.pt")
            self.assertTrue(reference.parent.is_dir())

    def test_absolute_weights_path_is_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            expected = Path(temp) / "weights" / "model.pt"
            reference = Path(_model_reference(str(expected), Path("unused")))
            self.assertEqual(reference, expected)
            self.assertTrue(expected.parent.is_dir())


if __name__ == "__main__":
    unittest.main()
