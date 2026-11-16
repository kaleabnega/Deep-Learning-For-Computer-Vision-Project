import csv
import tempfile
import unittest
from pathlib import Path

from fire_project.data import prepare


class PrepareTests(unittest.TestCase):
    def test_preserves_test_split_and_filters_smoke_boxes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "raw"
            for split, count in (("train", 20), ("test", 4)):
                for index in range(count):
                    images = source / split / "images"
                    labels = source / split / "labels"
                    images.mkdir(parents=True, exist_ok=True)
                    labels.mkdir(parents=True, exist_ok=True)
                    (images / f"{index}.jpg").write_bytes(b"synthetic")
                    label = "1 0.5 0.5 0.2 0.2\n" if index % 2 else "0 0.5 0.5 0.2 0.2\n"
                    (labels / f"{index}.txt").write_text(label)
            output = root / "prepared"
            summary = prepare(source, output, seed=7)
            self.assertEqual(summary["splits"]["test"]["total"], 4)
            self.assertEqual(summary["splits"]["test"]["fire"], 2)
            self.assertEqual(summary["splits"]["train"]["total"] + summary["splits"]["val"]["total"], 20)
            with (output / "manifest.csv").open(newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 24)
            self.assertTrue(all(Path(row["image"]).is_symlink() for row in rows))
            self.assertEqual((output / "test" / "labels" / "0.txt").read_text(), "")
            self.assertTrue((output / "test" / "labels" / "1.txt").read_text().startswith("0 "))

    def test_rejects_invalid_box(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "raw"
            (source / "images").mkdir(parents=True)
            (source / "labels").mkdir()
            (source / "images" / "bad.jpg").write_bytes(b"synthetic")
            (source / "labels" / "bad.txt").write_text("1 0.99 0.5 0.2 0.2\n")
            with self.assertRaisesRegex(ValueError, "out-of-bounds box"):
                prepare(source, Path(temp) / "prepared")

    def test_repair_records_clipped_box(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "raw"
            for split in ("train", "val", "test"):
                (source / split / "images").mkdir(parents=True)
                (source / split / "labels").mkdir()
                (source / split / "images" / "a.jpg").write_bytes(b"synthetic")
                (source / split / "labels" / "a.txt").write_text("1 0.99 0.5 0.2 0.2\n")
            output = Path(temp) / "prepared"
            summary = prepare(source, output, repair_invalid_boxes=True)
            self.assertEqual(summary["label_repairs"], {"clipped": 3})
            self.assertTrue((output / "test" / "labels" / "a.txt").read_text().startswith("0 "))

    def test_flat_archive_respects_alternate_fire_class(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "raw"
            (source / "images").mkdir(parents=True)
            (source / "labels").mkdir()
            for index in range(40):
                (source / "images" / f"{index}.jpg").write_bytes(b"synthetic")
                (source / "labels" / f"{index}.txt").write_text(
                    "0 0.5 0.5 0.2 0.2\n" if index % 2 else "1 0.5 0.5 0.2 0.2\n"
                )
            output = Path(temp) / "prepared"
            summary = prepare(source, output, fire_class_id=0)
            self.assertEqual(summary["split_mode"], "seeded stratified split from flat archive")
            self.assertEqual(sum(split["fire"] for split in summary["splits"].values()), 20)
            self.assertEqual(sum(split["total"] for split in summary["splits"].values()), 40)


if __name__ == "__main__":
    unittest.main()
