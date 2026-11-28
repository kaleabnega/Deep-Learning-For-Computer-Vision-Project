import csv
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from fire_project.analysis import audit_split_duplicates


class AnalysisTests(unittest.TestCase):
    def test_split_audit_reports_cross_split_duplicate(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            first = root / "train.jpg"
            second = root / "test.jpg"
            Image.new("RGB", (16, 16), "orange").save(first, format="PNG")
            second.write_bytes(first.read_bytes())
            manifest = root / "manifest.csv"
            with manifest.open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=["split", "image"])
                writer.writeheader()
                writer.writerow({"split": "train", "image": first})
                writer.writerow({"split": "test", "image": second})

            report = audit_split_duplicates(manifest, root / "audit.json")

            self.assertEqual(report["images_checked"], 2)
            self.assertEqual(report["exact_cross_split_groups"], 1)
            self.assertEqual(report["perceptual_cross_split_groups"], 1)
            self.assertTrue((root / "audit.json").is_file())


if __name__ == "__main__":
    unittest.main()
