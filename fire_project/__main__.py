"""Command-line entry point. Run with python -m fire_project --help."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="D-Fire classification and detection experiments")
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare", help="validate labels and make held-out splits")
    prepare.add_argument("--source", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--fire-class-id", type=int, choices=(0, 1), default=1)
    prepare.add_argument("--repair-invalid-boxes", action="store_true",
                         help="clip out-of-bounds boxes and discard zero-area boxes; log every change")

    cls = commands.add_parser("train-classifier", help="fine-tune ResNet18 using train and val only")
    cls.add_argument("--manifest", type=Path, required=True)
    cls.add_argument("--output", type=Path, required=True)
    cls.add_argument("--epochs", type=int, default=10)
    cls.add_argument("--batch-size", type=int, default=32)
    cls.add_argument("--learning-rate", type=float, default=1e-4)
    cls.add_argument("--seed", type=int, default=42)
    cls.add_argument("--device")
    cls.add_argument("--image-size", type=int, default=224)
    cls.add_argument("--augmentation", choices=("none", "basic", "strong"), default="basic")
    cls.add_argument("--freeze-backbone", action="store_true")

    cls_eval = commands.add_parser("eval-classifier", help="evaluate saved model once on test")
    cls_eval.add_argument("--manifest", type=Path, required=True)
    cls_eval.add_argument("--checkpoint", type=Path, required=True)
    cls_eval.add_argument("--output", type=Path, required=True)
    cls_eval.add_argument("--batch-size", type=int, default=32)
    cls_eval.add_argument("--device")

    cls_predict = commands.add_parser(
        "predict-classifier", help="classify an image or directory with saved ResNet18 weights"
    )
    cls_predict.add_argument("--checkpoint", type=Path, required=True)
    cls_predict.add_argument("--source", type=Path, required=True)
    cls_predict.add_argument("--output", type=Path, required=True)
    cls_predict.add_argument("--batch-size", type=int, default=32)
    cls_predict.add_argument("--device")

    det = commands.add_parser("train-detector", help="fine-tune YOLO using train and val only")
    det.add_argument("--data", type=Path, required=True)
    det.add_argument("--output", type=Path, required=True)
    det.add_argument("--model", default="yolo11n.pt")
    det.add_argument("--epochs", type=int, default=30)
    det.add_argument("--imgsz", type=int, default=640)
    det.add_argument("--batch", type=int, default=16)
    det.add_argument("--seed", type=int, default=42)
    det.add_argument("--device")

    det_eval = commands.add_parser("eval-detector", help="evaluate saved detector on test")
    det_eval.add_argument("--data", type=Path, required=True)
    det_eval.add_argument("--checkpoint", type=Path, required=True)
    det_eval.add_argument("--output", type=Path, required=True)
    det_eval.add_argument("--imgsz", type=int, default=640)
    det_eval.add_argument("--device")

    predict = commands.add_parser("predict-detector", help="save annotated image or video predictions")
    predict.add_argument("--checkpoint", type=Path, required=True)
    predict.add_argument("--source", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    predict.add_argument("--confidence", type=float, default=0.25)
    predict.add_argument("--image-size", type=int, default=768)
    predict.add_argument("--device")

    args = parser.parse_args()
    if args.command == "prepare":
        from .data import prepare as run
        result = run(args.source, args.output, args.seed, args.fire_class_id,
                     args.repair_invalid_boxes)
    elif args.command == "train-classifier":
        from .classifier import train as run
        result = run(args.manifest, args.output, args.epochs, args.batch_size,
                     args.learning_rate, args.seed, args.device, args.image_size,
                     args.augmentation, args.freeze_backbone)
    elif args.command == "eval-classifier":
        from .classifier import evaluate as run
        result = run(args.manifest, args.checkpoint, args.output, args.batch_size, args.device)
    elif args.command == "predict-classifier":
        from .classifier import predict as run
        result = run(args.checkpoint, args.source, args.output, args.device, args.batch_size)
    elif args.command == "train-detector":
        from .detector import train as run
        result = str(run(args.data, args.output, args.model, args.epochs,
                         args.imgsz, args.batch, args.seed, args.device))
    elif args.command == "eval-detector":
        from .detector import evaluate as run
        result = run(args.data, args.checkpoint, args.output, args.imgsz, args.device)
    else:
        from .detector import predict as run
        result = str(run(args.checkpoint, args.source, args.output, args.confidence,
                         args.image_size, args.device))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
