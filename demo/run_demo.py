"""Run the included YOLO11s fire detector on an image, directory, or video."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = ROOT / "models" / "fire_detector_yolo11s_best.pt"
DEFAULT_SOURCE = ROOT / "inputs" / "constructed_test_sequence.mp4"
DEFAULT_OUTPUT = ROOT / "outputs"
CHECKPOINT_SHA256 = "fff394475d7b0074c0358513e32d7b10465295a125a6b786514452d232814570"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load the final fire detector and save annotated predictions."
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--image-size", type=int, default=768)
    parser.add_argument("--device", help="Ultralytics device, for example 0 or cpu")
    parser.add_argument(
        "--skip-checksum",
        action="store_true",
        help="Allow a different checkpoint when --checkpoint is supplied.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = args.checkpoint.expanduser().resolve()
    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()

    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    if not source.exists():
        raise FileNotFoundError(f"Input source not found: {source}")
    if not 0.0 <= args.confidence <= 1.0:
        raise ValueError("--confidence must be between 0 and 1")

    checkpoint_hash = sha256(checkpoint)
    if not args.skip_checksum and checkpoint == DEFAULT_CHECKPOINT.resolve():
        if checkpoint_hash != CHECKPOINT_SHA256:
            raise RuntimeError(
                "The included checkpoint failed its SHA-256 integrity check: "
                f"{checkpoint_hash}"
            )

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("Install the project dependencies with: pip install -r requirements.txt") from exc

    options = {
        "source": str(source),
        "conf": args.confidence,
        "imgsz": args.image_size,
        "save": True,
        "project": str(output),
        "name": "predictions",
        "exist_ok": True,
        "stream": True,
    }
    if args.device:
        options["device"] = args.device

    model = YOLO(str(checkpoint))
    result_count = sum(1 for _ in model.predict(**options))
    prediction_dir = output / "predictions"
    summary = {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_hash,
        "source": str(source),
        "confidence": args.confidence,
        "image_size": args.image_size,
        "device": args.device or "Ultralytics automatic selection",
        "frames_or_images": result_count,
        "output": str(prediction_dir),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "demo_run.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
