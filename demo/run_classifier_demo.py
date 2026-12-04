"""Run the included ResNet18 fire classifier on the example image."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


DEMO_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = DEMO_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))

from fire_project.classifier import predict


DEFAULT_CHECKPOINT = DEMO_ROOT / "models" / "resnet18_fire_classifier_best.pt"
DEFAULT_SOURCE = DEMO_ROOT / "inputs" / "classifier_example.jpg"
DEFAULT_OUTPUT = DEMO_ROOT / "outputs" / "classifier_example_prediction.json"
CHECKPOINT_SHA256 = "3ac962723081dcb6027e52e990f133b01a31bf7c2900906fdf4e29c3feda17bc"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load the trained ResNet18 and classify an image or directory."
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", help="PyTorch device, for example cuda:0 or cpu")
    parser.add_argument(
        "--skip-checksum", action="store_true",
        help="Allow a different file at the default checkpoint path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = args.checkpoint.expanduser().resolve()
    if checkpoint == DEFAULT_CHECKPOINT.resolve() and not args.skip_checksum:
        actual = sha256(checkpoint)
        if actual != CHECKPOINT_SHA256:
            raise RuntimeError(
                f"The included classifier checkpoint failed its integrity check: {actual}"
            )
    result = predict(checkpoint, args.source, args.output,
                     device=args.device, batch_size=args.batch_size)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
