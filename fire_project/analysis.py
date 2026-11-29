"""Plots, integrity checks, and qualitative analysis for the final project."""

from __future__ import annotations

import csv
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def audit_split_duplicates(manifest: Path, output: Path) -> dict:
    """Find exact files and identical 64-bit difference hashes across splits."""
    try:
        from PIL import Image
    except ImportError as exc:
        raise SystemExit("Install Pillow before running the split audit") from exc

    rows = _read_csv(manifest)
    exact: dict[str, list[dict]] = defaultdict(list)
    perceptual: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        image_path = Path(row["image"])
        digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
        exact[digest].append({"split": row["split"], "image": str(image_path)})
        with Image.open(image_path) as image:
            gray = image.convert("L").resize((9, 8))
            pixels = [gray.getpixel((x, y)) for y in range(8) for x in range(9)]
        bits = [pixels[y * 9 + x] > pixels[y * 9 + x + 1]
                for y in range(8) for x in range(8)]
        dhash = f"{sum(int(bit) << index for index, bit in enumerate(bits)):016x}"
        perceptual[dhash].append({"split": row["split"], "image": str(image_path)})

    def cross_split(groups):
        return [items for items in groups.values()
                if len(items) > 1 and len({item["split"] for item in items}) > 1]

    exact_matches = cross_split(exact)
    perceptual_matches = cross_split(perceptual)
    report = {
        "method": "SHA-256 exact matching and identical 64-bit difference-hash matching",
        "images_checked": len(rows),
        "exact_cross_split_groups": len(exact_matches),
        "perceptual_cross_split_groups": len(perceptual_matches),
        "exact_matches": exact_matches,
        "perceptual_matches": perceptual_matches,
        "limitation": "Identical difference hashes flag likely visual duplicates but do not exhaustively find every near duplicate.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def plot_classifier_results(history_csv: Path, predictions_csv: Path,
                            output_dir: Path) -> list[Path]:
    """Create the promised classifier curves and confusion matrix."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        from sklearn.metrics import (ConfusionMatrixDisplay, auc, confusion_matrix,
                                     precision_recall_curve, roc_curve)
    except ImportError as exc:
        raise SystemExit("Install matplotlib, numpy, and scikit-learn first") from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    history = _read_csv(history_csv)
    predictions = _read_csv(predictions_csv)
    epochs = [int(row["epoch"]) for row in history]

    figure, left = plt.subplots(figsize=(7, 4))
    left.plot(epochs, [float(row["train_loss"]) for row in history], marker="o", label="Train loss")
    left.set(xlabel="Epoch", ylabel="Training loss")
    right = left.twinx()
    right.plot(epochs, [float(row["val_f2"]) for row in history], color="tab:orange",
               marker="o", label="Validation F2")
    right.set_ylabel("Validation F2")
    lines = left.lines + right.lines
    left.legend(lines, [line.get_label() for line in lines], loc="best")
    figure.tight_layout()
    training_path = output_dir / "classifier_training_curves.png"
    figure.savefig(training_path, dpi=180)
    plt.close(figure)

    labels = np.asarray([int(row["label"]) for row in predictions])
    probabilities = np.asarray([float(row["probability"]) for row in predictions])
    predicted = np.asarray([int(row["prediction"]) for row in predictions])
    matrix = confusion_matrix(labels, predicted, labels=[0, 1])
    figure, axis = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(matrix, display_labels=["No fire", "Fire"]).plot(ax=axis, cmap="Oranges")
    figure.tight_layout()
    confusion_path = output_dir / "classifier_confusion_matrix.png"
    figure.savefig(confusion_path, dpi=180)
    plt.close(figure)

    false_positive_rate, true_positive_rate, _ = roc_curve(labels, probabilities)
    precision, recall, _ = precision_recall_curve(labels, probabilities)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(false_positive_rate, true_positive_rate,
                 label=f"AUC = {auc(false_positive_rate, true_positive_rate):.4f}")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray")
    axes[0].set(xlabel="False-positive rate", ylabel="True-positive rate", title="ROC curve")
    axes[0].legend()
    axes[1].plot(recall, precision)
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve")
    figure.tight_layout()
    curves_path = output_dir / "classifier_roc_pr_curves.png"
    figure.savefig(curves_path, dpi=180)
    plt.close(figure)
    return [training_path, confusion_path, curves_path]


def generate_gradcam(checkpoint: Path, predictions_csv: Path, output: Path,
                     device: str = "cuda:0") -> Path:
    """Save one Grad-CAM example for TP, TN, FP, and FN when available."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        import torch
        from PIL import Image
        from torchvision import models, transforms
    except ImportError as exc:
        raise SystemExit("Install the training and plotting dependencies first") from exc

    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    image_size = int(saved.get("image_size", 224))
    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 1)
    model.load_state_dict(saved["model_state"])
    model.to(device).eval()
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    groups = {"True positive": None, "True negative": None,
              "False positive": None, "False negative": None}
    for row in _read_csv(predictions_csv):
        label, prediction = int(row["label"]), int(row["prediction"])
        name = ("True positive" if label == prediction == 1 else
                "True negative" if label == prediction == 0 else
                "False positive" if label == 0 else "False negative")
        groups[name] = groups[name] or row

    examples = [(name, row) for name, row in groups.items() if row is not None]
    figure, axes = plt.subplots(2, len(examples), figsize=(4 * len(examples), 7), squeeze=False)
    for column, (name, row) in enumerate(examples):
        activations = []

        def capture_activation(_module, _inputs, result):
            result.retain_grad()
            activations.append(result)

        forward = model.layer4[-1].register_forward_hook(capture_activation)
        with Image.open(row["image"]) as source:
            original = source.convert("RGB")
            tensor = transform(original).unsqueeze(0).to(device)
        model.zero_grad(set_to_none=True)
        logit = model(tensor).flatten()[0]
        logit.backward()
        weights = activations[0].grad.mean(dim=(2, 3), keepdim=True)
        heatmap = torch.relu((weights * activations[0]).sum(dim=1)).squeeze()
        heatmap -= heatmap.min()
        heatmap /= heatmap.max().clamp_min(1e-8)
        heatmap = torch.nn.functional.interpolate(heatmap[None, None],
                                                   size=(original.height, original.width),
                                                   mode="bilinear", align_corners=False)[0, 0]
        probability = torch.sigmoid(logit).item()
        forward.remove()
        axes[0, column].imshow(original)
        axes[0, column].set_title(f"{name}\nP(fire)={probability:.3f}")
        axes[1, column].imshow(original)
        axes[1, column].imshow(heatmap.detach().cpu().numpy(), cmap="jet", alpha=0.45)
        for row_axis in (axes[0, column], axes[1, column]):
            row_axis.axis("off")
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)
    return output


def detector_threshold_sweep(data_yaml: Path, checkpoint: Path, output_dir: Path,
                             thresholds=(0.1, 0.25, 0.4),
                             imgsz: int = 768, device: str = "0") -> dict:
    """Select an operational detector threshold from validation F2."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("Install ultralytics and matplotlib first") from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    model = YOLO(str(checkpoint))
    for threshold in thresholds:
        result = model.val(data=str(data_yaml), split="val", imgsz=imgsz, conf=threshold,
                           device=device, project=str(output_dir / "validation_runs"),
                           name=f"conf_{threshold:.2f}", exist_ok=True, plots=False, verbose=False)
        precision, recall = float(result.box.mp), float(result.box.mr)
        f2 = 5 * precision * recall / (4 * precision + recall) if 4 * precision + recall else 0.0
        rows.append({"threshold": threshold, "precision": precision, "recall": recall,
                     "f2": f2, "map50": float(result.box.map50),
                     "map50_95": float(result.box.map)})
    with (output_dir / "detector_thresholds.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    best = max(rows, key=lambda row: row["f2"])
    (output_dir / "selected_threshold.json").write_text(json.dumps(best, indent=2) + "\n")
    figure, axis = plt.subplots(figsize=(7, 4))
    for metric in ("precision", "recall", "f2"):
        axis.plot([row["threshold"] for row in rows], [row[metric] for row in rows],
                  marker="o", label=metric.capitalize())
    axis.set(xlabel="Confidence threshold", ylabel="Score", ylim=(0, 1))
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "detector_threshold_tradeoff.png", dpi=180)
    plt.close(figure)
    return best


def detector_examples(manifest: Path, checkpoint: Path, output_dir: Path,
                      confidence: float, imgsz: int = 768, device: str = "0",
                      examples_per_group: int = 2, batch_size: int = 8) -> dict:
    """Run test images once and save predicted/ground-truth composites by outcome."""
    try:
        from PIL import Image, ImageDraw
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("Install Pillow and ultralytics first") from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [row for row in _read_csv(manifest) if row["split"] == "test"]
    groups = defaultdict(list)
    records = []
    model = YOLO(str(checkpoint))
    # Ultralytics treats a Python list of image paths as one in-memory batch. Passing
    # the complete test set here can therefore request tens of GiB even with
    # stream=True. Bound each list so preprocessing and inference remain within a T4.
    for start in range(0, len(rows), batch_size):
        batch_rows = rows[start:start + batch_size]
        results = model.predict(source=[row["image"] for row in batch_rows],
                                conf=confidence, imgsz=imgsz, device=device,
                                stream=True, verbose=False)
        for row, result in zip(batch_rows, results):
            label = int(row["fire"])
            prediction = int(len(result.boxes) > 0)
            group = ("true_positive" if label == prediction == 1 else
                     "true_negative" if label == prediction == 0 else
                     "false_positive" if label == 0 else "false_negative")
            records.append({"image": row["image"], "category": row["category"],
                            "label": label, "prediction": prediction,
                            "detections": len(result.boxes), "outcome": group})
            if len(groups[group]) >= examples_per_group:
                continue
            with Image.open(row["image"]) as source:
                truth = source.convert("RGB")
            label_path = (Path(row["image"]).parent.parent / "labels" /
                          f"{Path(row['image']).stem}.txt")
            draw = ImageDraw.Draw(truth)
            for line in label_path.read_text().splitlines():
                _, x, y, width, height = map(float, line.split())
                left, top = (x - width / 2) * truth.width, (y - height / 2) * truth.height
                right, bottom = (x + width / 2) * truth.width, (y + height / 2) * truth.height
                draw.rectangle((left, top, right, bottom), outline="lime",
                               width=max(2, truth.width // 300))
            predicted = Image.fromarray(result.plot()[..., ::-1]).convert("RGB")
            predicted = predicted.resize(truth.size)
            canvas = Image.new("RGB", (truth.width * 2, truth.height), "white")
            canvas.paste(truth, (0, 0))
            canvas.paste(predicted, (truth.width, 0))
            path = output_dir / f"{group}_{len(groups[group]) + 1}.jpg"
            canvas.save(path, quality=92)
            groups[group].append(str(path))
    with (output_dir / "detector_image_outcomes.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    summary = {group: sum(row["outcome"] == group for row in records)
               for group in ("true_positive", "true_negative", "false_positive", "false_negative")}
    summary["examples"] = dict(groups)
    (output_dir / "detector_error_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def benchmark_detector(checkpoint: Path, images: list[Path], output: Path,
                       confidence: float, imgsz: int = 768, device: str = "0",
                       warmup: int = 20, timed: int = 200) -> dict:
    """Measure end-to-end single-image prediction speed after GPU warm-up."""
    try:
        import torch
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("Install torch and ultralytics first") from exc
    if not images:
        raise ValueError("At least one benchmark image is required")
    model = YOLO(str(checkpoint))
    options = {"conf": confidence, "imgsz": imgsz, "device": device, "verbose": False}
    for index in range(warmup):
        model.predict(source=str(images[index % len(images)]), **options)
    torch.cuda.synchronize()
    started = time.perf_counter()
    for index in range(timed):
        model.predict(source=str(images[index % len(images)]), **options)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    result = {"scope": "end-to-end Ultralytics predict call, excluding file enumeration",
              "warmup_images": warmup, "timed_images": timed,
              "total_seconds": seconds, "milliseconds_per_image": 1000 * seconds / timed,
              "frames_per_second": timed / seconds, "image_size": imgsz,
              "confidence": confidence, "device": device}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result
