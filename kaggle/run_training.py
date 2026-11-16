"""Run the D-Fire experiments from a Kaggle notebook or a local Python process.

The data source may be a read-only Kaggle input directory. Preparation writes
labels and symlinks into the writable output directory and records its own paths.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fire_project.classifier import evaluate as eval_classifier
from fire_project.classifier import train as train_classifier
from fire_project.data import prepare
from fire_project.detector import evaluate as eval_detector
from fire_project.detector import train as train_detector


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare D-Fire and run fire detection baselines")
    parser.add_argument("--source", type=Path, required=True,
                        help="directory containing train/val/test images and labels")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepared", type=Path,
                        help="scratch path for generated labels and image symlinks; defaults to output/prepared")
    parser.add_argument("--classifier-epochs", type=int, default=10)
    parser.add_argument("--detector-epochs", type=int, default=30)
    parser.add_argument("--classifier-batch", type=int, default=32)
    parser.add_argument("--detector-batch", type=int, default=16,
                        help="global batch across all detector GPUs")
    parser.add_argument("--detector-device", default="auto",
                        help="auto, 0, or 0,1")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--skip-classifier", action="store_true")
    parser.add_argument("--skip-detector", action="store_true")
    args = parser.parse_args()

    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not all((source / split / "images").is_dir() and
               (source / split / "labels").is_dir() for split in ("train", "val", "test")):
        parser.error(f"D-Fire train/val/test images and labels not found under {source}")
    if not args.prepare_only and args.skip_classifier and args.skip_detector:
        parser.error("Both models are skipped")
    if args.detector_batch < 1 or args.classifier_batch < 1:
        parser.error("Batch sizes must be positive")

    prepared = args.prepared.expanduser().resolve() if args.prepared else output / "prepared"
    summary_file = prepared / "summary.json"
    if prepared.exists():
        if not summary_file.exists():
            parser.error(f"Incomplete prepared directory: {prepared}")
        summary = json.loads(summary_file.read_text())
        if summary["source"] != str(source) or summary["fire_class_id_in_source"] != 1:
            parser.error("Existing prepared data belongs to another source or class mapping")
        print(f"Reusing prepared data: {prepared}", flush=True)
    else:
        summary = prepare(source, prepared, repair_invalid_boxes=True)
        print("Prepared D-Fire:", json.dumps(summary["splits"], indent=2), flush=True)

    expected = {"train": 15499, "val": 1722, "test": 4306}
    actual = {split: summary["splits"][split]["total"] for split in expected}
    if actual != expected:
        parser.error(f"Unexpected split sizes {actual}; expected {expected}")
    if args.prepare_only:
        return

    import torch

    if not torch.cuda.is_available():
        parser.error("No CUDA GPU available; enable a Kaggle GPU accelerator")
    gpu_count = torch.cuda.device_count()
    if args.detector_device == "auto":
        detector_device = "0,1" if gpu_count >= 2 else "0"
    else:
        detector_device = args.detector_device
    selected = [int(item) for item in detector_device.split(",")]
    if not selected or any(index < 0 or index >= gpu_count for index in selected):
        parser.error(f"Detector device {detector_device!r} is invalid for {gpu_count} GPUs")
    if args.detector_batch < len(selected) or args.detector_batch % len(selected):
        parser.error("Detector global batch must be divisible by the number of GPUs")
    output.mkdir(parents=True, exist_ok=True)
    run_info = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(source), "output": str(output), "prepared": str(prepared),
        "torch_version": torch.__version__,
        "gpu_names": [torch.cuda.get_device_name(i) for i in range(gpu_count)],
        "classifier_epochs": args.classifier_epochs,
        "detector_epochs": args.detector_epochs,
        "classifier_batch": args.classifier_batch,
        "detector_batch": args.detector_batch,
        "detector_device": detector_device,
        "status": "running",
    }
    info_path = output / "run_info.json"
    info_path.write_text(json.dumps(run_info, indent=2) + "\n")
    try:
        if not args.skip_classifier:
            classifier_dir = output / "classifier"
            train_classifier(prepared / "manifest.csv", classifier_dir,
                             epochs=args.classifier_epochs,
                             batch_size=args.classifier_batch, device="cuda:0")
            eval_classifier(prepared / "manifest.csv", classifier_dir / "best.pt",
                            classifier_dir / "test_metrics.json", device="cuda:0")
        if not args.skip_detector:
            detector_dir = output / "detector"
            checkpoint = train_detector(prepared / "data.yaml", detector_dir,
                                        epochs=args.detector_epochs,
                                        batch=args.detector_batch,
                                        device=detector_device)
            eval_detector(prepared / "data.yaml", checkpoint,
                          detector_dir / "test_metrics.json", device="0")
    except BaseException as exc:
        run_info["status"] = "failed"
        run_info["error"] = f"{type(exc).__name__}: {exc}"
        info_path.write_text(json.dumps(run_info, indent=2) + "\n")
        raise
    run_info["status"] = "complete"
    run_info["finished_utc"] = datetime.now(timezone.utc).isoformat()
    info_path.write_text(json.dumps(run_info, indent=2) + "\n")
    print(f"Finished. Download results from {output}", flush=True)


if __name__ == "__main__":
    main()
