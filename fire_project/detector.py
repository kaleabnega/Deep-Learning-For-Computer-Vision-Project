"""Ultralytics YOLO training and final test evaluation."""

from __future__ import annotations

import json
from pathlib import Path


def _yolo():
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("Install the training dependencies from requirements.txt first") from exc
    return YOLO


def _model_reference(model_name: str, output: Path) -> str:
    """Put downloadable Ultralytics weights in a writable experiment directory."""
    model_path = Path(model_name).expanduser()
    if model_path.suffix.lower() != ".pt" or model_path.exists():
        return str(model_path)
    if model_path.is_absolute():
        model_path.parent.mkdir(parents=True, exist_ok=True)
        return str(model_path)
    destination = (output / "pretrained" / model_path.name).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    return str(destination)


def train(data_yaml: Path, output: Path, model_name: str = "yolo11n.pt",
          epochs: int = 30, imgsz: int = 640, batch: int = 16, seed: int = 42,
          device: str | None = None) -> Path:
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    YOLO = _yolo()
    output.mkdir(parents=True, exist_ok=True)
    options = {"data": str(data_yaml.resolve()), "epochs": epochs, "imgsz": imgsz,
               "batch": batch, "seed": seed, "project": str(output.resolve()),
               "name": "train", "exist_ok": True}
    if device:
        options["device"] = device
    YOLO(_model_reference(model_name, output)).train(**options)
    checkpoint = output / "train" / "weights" / "best.pt"
    if not checkpoint.exists():
        raise RuntimeError(f"Training finished without {checkpoint}")
    return checkpoint


def evaluate(data_yaml: Path, checkpoint: Path, output: Path, imgsz: int = 640,
             device: str | None = None) -> dict:
    YOLO = _yolo()
    options = {"data": str(data_yaml.resolve()), "split": "test", "imgsz": imgsz,
               "project": str(output.parent.resolve()), "name": "test_validation", "exist_ok": True}
    if device:
        options["device"] = device
    result = YOLO(str(checkpoint.resolve())).val(**options)
    # The prepared detector has one class, fire, so aggregate and per-class metrics coincide.
    metrics = {"precision": float(result.box.mp), "recall": float(result.box.mr),
               "map50": float(result.box.map50), "map50_95": float(result.box.map)}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def predict(checkpoint: Path, source: Path, output: Path, confidence: float = 0.25,
            imgsz: int = 768, device: str | None = None) -> Path:
    YOLO = _yolo()
    options = {"source": str(source.resolve()), "conf": confidence, "save": True,
               "imgsz": imgsz,
               "project": str(output.resolve()), "name": "predictions", "exist_ok": True}
    if device:
        options["device"] = device
    YOLO(str(checkpoint.resolve())).predict(**options)
    return output / "predictions"
