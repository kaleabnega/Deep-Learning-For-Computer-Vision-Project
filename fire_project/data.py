"""Validate D-Fire labels and make held-out classification/detection splits."""

from __future__ import annotations

import csv
import json
import math
import os
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class Record:
    image: Path
    boxes: tuple[tuple[int, float, float, float, float], ...]
    source_split: str

    @property
    def category(self) -> str:
        ids = {box[0] for box in self.boxes}
        if ids == {0, 1}:
            return "fire_and_smoke"
        if ids == {1}:
            return "fire_only"
        if ids == {0}:
            return "smoke_only"
        return "neither"

    @property
    def fire(self) -> int:
        return int(any(box[0] == 1 for box in self.boxes))


def _read_boxes(label: Path, fire_class_id: int, repair: bool = False,
                issues: list[dict] | None = None) -> tuple[tuple[int, float, float, float, float], ...]:
    if not label.exists():
        return ()
    boxes = []
    for line_number, line in enumerate(label.read_text().splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"{label}:{line_number}: expected 5 YOLO fields")
        try:
            cls = int(fields[0])
            coords = tuple(float(value) for value in fields[1:])
        except ValueError as exc:
            raise ValueError(f"{label}:{line_number}: invalid numeric value") from exc
        if cls not in {0, 1} or not all(math.isfinite(value) for value in coords):
            raise ValueError(f"{label}:{line_number}: invalid class or coordinates")
        x, y, w, h = coords
        invalid = (w <= 0 or h <= 0 or not all(0 <= value <= 1 for value in coords)
                   or x - w / 2 < -1e-6 or x + w / 2 > 1 + 1e-6
                   or y - h / 2 < -1e-6 or y + h / 2 > 1 + 1e-6)
        if invalid:
            if not repair:
                raise ValueError(f"{label}:{line_number}: invalid or out-of-bounds box")
            if w <= 0 or h <= 0:
                corrected = None
            else:
                left, top = max(0.0, x - w / 2), max(0.0, y - h / 2)
                right, bottom = min(1.0, x + w / 2), min(1.0, y + h / 2)
                corrected = ((left + right) / 2, (top + bottom) / 2,
                             right - left, bottom - top) if right > left and bottom > top else None
            if issues is not None:
                issues.append({"label": str(label), "line": line_number,
                               "action": "clipped" if corrected else "discarded",
                               "original": line, "corrected": "" if corrected is None else
                               f"{cls} {' '.join(f'{value:.8f}' for value in corrected)}"})
            if corrected is None:
                continue
            x, y, w, h = corrected
        # Normalize the selected fire class to 1 internally.
        boxes.append((int(cls == fire_class_id), x, y, w, h))
    return tuple(boxes)


def _scan(images: Path, labels: Path, split: str, fire_class_id: int,
          repair: bool, issues: list[dict]) -> list[Record]:
    if not images.is_dir():
        raise FileNotFoundError(f"Image directory missing: {images}")
    if not labels.is_dir():
        raise FileNotFoundError(f"Label directory missing: {labels}")
    paths = sorted(path for path in images.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise ValueError(f"No images in {images}")
    records = []
    for image in paths:
        relative = image.relative_to(images)
        records.append(Record(image, _read_boxes(labels / relative.with_suffix(".txt"), fire_class_id,
                                                  repair, issues), split))
    return records


def _partition(records: list[Record], fractions: tuple[float, ...], seed: int) -> list[list[Record]]:
    buckets: dict[str, list[Record]] = defaultdict(list)
    for record in records:
        buckets[record.category].append(record)
    rng = random.Random(seed)
    result = [[] for _ in fractions]
    for bucket in buckets.values():
        rng.shuffle(bucket)
        start = 0
        for index, fraction in enumerate(fractions[:-1]):
            end = start + round(len(bucket) * fraction)
            result[index].extend(bucket[start:end])
            start = end
        result[-1].extend(bucket[start:])
    for split in result:
        rng.shuffle(split)
    return result


def prepare(source: Path, output: Path, seed: int = 42, fire_class_id: int = 1,
            repair_invalid_boxes: bool = False) -> dict:
    source = source.expanduser().resolve()
    output = output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}. Choose a new directory.")
    if fire_class_id not in (0, 1):
        raise ValueError("fire_class_id must be 0 or 1")
    issues: list[dict] = []
    if (source / "train" / "images").is_dir():
        train = _scan(source / "train" / "images", source / "train" / "labels", "train", fire_class_id,
                      repair_invalid_boxes, issues)
        if (source / "val" / "images").is_dir():
            val = _scan(source / "val" / "images", source / "val" / "labels", "val", fire_class_id,
                        repair_invalid_boxes, issues)
        else:
            train, val = _partition(train, (0.9, 0.1), seed)
        test = _scan(source / "test" / "images", source / "test" / "labels", "test", fire_class_id,
                     repair_invalid_boxes, issues)
        split_mode = "provided test split"
    else:
        all_records = _scan(source / "images", source / "labels", "flat", fire_class_id,
                            repair_invalid_boxes, issues)
        train, val, test = _partition(all_records, (0.7, 0.15, 0.15), seed)
        split_mode = "seeded stratified split from flat archive"
    splits = {"train": train, "val": val, "test": test}
    if not all(splits.values()):
        raise ValueError("Each split must have at least one image")
    source_paths = [record.image.resolve() for rows in splits.values() for record in rows]
    if len(source_paths) != len(set(source_paths)):
        raise ValueError("An image appears in more than one split")

    output.mkdir(parents=True)
    with (output / "manifest.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["split", "image", "fire", "category", "source_image"])
        writer.writeheader()
        for split, rows in splits.items():
            image_dir = output / split / "images"
            label_dir = output / split / "labels"
            image_dir.mkdir(parents=True)
            label_dir.mkdir(parents=True)
            seen_names = set()
            seen_stems = set()
            for record in rows:
                if record.image.name in seen_names:
                    raise ValueError(f"Duplicate filename within {split}: {record.image.name}")
                if record.image.stem in seen_stems:
                    raise ValueError(f"Duplicate image stem within {split}: {record.image.stem}")
                seen_names.add(record.image.name)
                seen_stems.add(record.image.stem)
                destination = image_dir / record.image.name
                os.symlink(record.image, destination)
                fire_boxes = [box for box in record.boxes if box[0] == 1]
                (label_dir / f"{record.image.stem}.txt").write_text("".join(
                    f"0 {x:.8f} {y:.8f} {w:.8f} {h:.8f}\n" for _, x, y, w, h in fire_boxes
                ))
                writer.writerow({"split": split, "image": str(destination), "fire": record.fire,
                                 "category": record.category, "source_image": str(record.image)})
    (output / "data.yaml").write_text(
        f"path: {json.dumps(str(output))}\ntrain: train/images\nval: val/images\ntest: test/images\nnames:\n  0: fire\n"
    )
    with (output / "label_repairs.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["label", "line", "action", "original", "corrected"])
        writer.writeheader()
        writer.writerows(issues)
    summary = {"source": str(source), "output": str(output), "seed": seed,
               "fire_class_id_in_source": fire_class_id, "split_mode": split_mode,
               "label_repairs": dict(Counter(issue["action"] for issue in issues)),
               "splits": {name: {"total": len(rows), "fire": sum(row.fire for row in rows),
                                 "categories": dict(Counter(row.category for row in rows))}
                          for name, rows in splits.items()}}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
