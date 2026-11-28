"""ResNet18 fire/no-fire training and held-out evaluation."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path


def _dependencies():
    try:
        import numpy as np
        import torch
        from PIL import Image
        from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
        from torch.utils.data import DataLoader, Dataset
        from torchvision import models, transforms
    except ImportError as exc:
        raise SystemExit("Install the training dependencies from requirements.txt first") from exc
    return np, torch, Image, accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, DataLoader, Dataset, models, transforms


def _rows(manifest: Path, split: str) -> list[dict]:
    with manifest.open(newline="") as file:
        rows = [row for row in csv.DictReader(file) if row["split"] == split]
    if not rows:
        raise ValueError(f"No {split} rows in {manifest}")
    return rows


def _scores(labels, probabilities, threshold: float):
    np, _, _, accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, *_ = _dependencies()
    truth = np.asarray(labels, dtype=int)
    probability = np.asarray(probabilities, dtype=float)
    prediction = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(truth, prediction, labels=[0, 1]).ravel()
    precision = precision_score(truth, prediction, zero_division=0)
    recall = recall_score(truth, prediction, zero_division=0)
    f2 = 5 * precision * recall / (4 * precision + recall) if 4 * precision + recall else 0.0
    return {"threshold": threshold, "accuracy": accuracy_score(truth, prediction),
            "precision": precision, "recall": recall,
            "f1": f1_score(truth, prediction, zero_division=0), "f2": f2,
            "roc_auc": roc_auc_score(truth, probability) if len(set(truth)) == 2 else None,
            "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
            "n_images": len(truth)}


def _best_threshold(labels, probabilities) -> float:
    # Optimize F2 on validation only; recall is weighted twice as much as precision.
    best = (-1.0, 0.5)
    for step in range(5, 96):
        threshold = step / 100
        metric = _scores(labels, probabilities, threshold)
        if metric["f2"] > best[0]:
            best = (metric["f2"], threshold)
    return best[1]


def _make_dataset(rows, augmentation: str | bool, image_size: int = 224):
    _, torch, Image, *_, Dataset, models, transforms = _dependencies()
    if isinstance(augmentation, bool):
        augmentation = "basic" if augmentation else "none"
    if augmentation not in {"none", "basic", "strong"}:
        raise ValueError("augmentation must be one of: none, basic, strong")
    if image_size < 32:
        raise ValueError("image_size must be at least 32")
    if augmentation == "strong":
        # Keep geometry conservative so a positive crop is unlikely to remove a small flame.
        spatial = [transforms.Resize((image_size, image_size)),
                   transforms.RandomHorizontalFlip(),
                   transforms.RandomAffine(degrees=7, translate=(0.03, 0.03), scale=(0.95, 1.05))]
        appearance = [transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.15)]
    else:
        spatial = [transforms.Resize((image_size, image_size))]
        appearance = ([transforms.RandomHorizontalFlip(),
                       transforms.ColorJitter(brightness=0.2, contrast=0.2)]
                      if augmentation == "basic" else [])
    transform = transforms.Compose([
        *spatial, *appearance,
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        *([transforms.RandomErasing(p=0.05, scale=(0.01, 0.04))]
          if augmentation == "strong" else []),
    ])

    class FireDataset(Dataset):
        def __len__(self):
            return len(rows)

        def __getitem__(self, index):
            row = rows[index]
            with Image.open(row["image"]) as image:
                tensor = transform(image.convert("RGB"))
            return tensor, torch.tensor(float(row["fire"]), dtype=torch.float32)

    return FireDataset()


def _predict(model, loader, device):
    _, torch, *_ = _dependencies()
    model.eval()
    labels, probabilities = [], []
    with torch.no_grad():
        for images, targets in loader:
            logits = model(images.to(device)).flatten()
            labels.extend(targets.int().tolist())
            probabilities.extend(torch.sigmoid(logits).cpu().tolist())
    return labels, probabilities


def _write_predictions(path: Path, rows: list[dict], labels, probabilities,
                       threshold: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["image", "category", "label", "probability", "prediction"])
        writer.writeheader()
        for row, label, probability in zip(rows, labels, probabilities):
            writer.writerow({"image": row["image"], "category": row.get("category", ""),
                             "label": int(label), "probability": float(probability),
                             "prediction": int(probability >= threshold)})


def train(manifest: Path, output: Path, epochs: int = 10, batch_size: int = 32,
          learning_rate: float = 1e-4, seed: int = 42, device: str | None = None,
          image_size: int = 224, augmentation: str = "basic",
          freeze_backbone: bool = False) -> dict:
    _, torch, *tail = _dependencies()
    DataLoader, models = tail[-4], tail[-2]
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    train_rows = _rows(manifest, "train")
    val_rows = _rows(manifest, "val")
    positives = sum(int(row["fire"]) for row in train_rows)
    if positives == 0 or positives == len(train_rows):
        raise ValueError("Training split needs both fire and no-fire images")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = torch.nn.Linear(model.fc.in_features, 1)
    if freeze_backbone:
        for name, parameter in model.named_parameters():
            parameter.requires_grad = name.startswith("fc.")
    model.to(device)
    train_loader = DataLoader(_make_dataset(train_rows, augmentation, image_size),
                              batch_size=batch_size, shuffle=True,
                              pin_memory=device.startswith("cuda"))
    val_loader = DataLoader(_make_dataset(val_rows, "none", image_size), batch_size=batch_size,
                            pin_memory=device.startswith("cuda"))
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(len(train_rows) - positives) / positives], device=device))
    optimizer = torch.optim.AdamW((parameter for parameter in model.parameters()
                                   if parameter.requires_grad), lr=learning_rate)
    output.mkdir(parents=True, exist_ok=True)
    history = []
    best_f2 = -1.0
    best_metrics = None
    best_predictions = None
    for epoch in range(1, epochs + 1):
        model.train()
        if freeze_backbone:
            model.eval()
            model.fc.train()
        loss_sum = 0.0
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images).flatten(), targets)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(images)
        labels, probabilities = _predict(model, val_loader, device)
        threshold = _best_threshold(labels, probabilities)
        metrics = _scores(labels, probabilities, threshold)
        f2 = metrics["f2"]
        history.append({"epoch": epoch, "train_loss": loss_sum / len(train_rows), "val_f2": f2,
                        **{key: value for key, value in metrics.items() if key not in ("confusion_matrix", "n_images")}})
        print(f"epoch {epoch}/{epochs}: loss={history[-1]['train_loss']:.4f} val_f2={f2:.4f}")
        if f2 > best_f2:
            best_f2, best_metrics = f2, metrics
            best_predictions = (labels, probabilities)
            torch.save({"model_state": model.state_dict(), "threshold": threshold,
                        "epoch": epoch, "seed": seed, "image_size": image_size,
                        "augmentation": augmentation, "freeze_backbone": freeze_backbone},
                       output / "best.pt")
    with (output / "history.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    (output / "validation_metrics.json").write_text(json.dumps(best_metrics, indent=2) + "\n")
    _write_predictions(output / "validation_predictions.csv", val_rows,
                       best_predictions[0], best_predictions[1], best_metrics["threshold"])
    return best_metrics


def evaluate(manifest: Path, checkpoint: Path, output: Path, batch_size: int = 32,
             device: str | None = None) -> dict:
    _, torch, *tail = _dependencies()
    DataLoader, models = tail[-4], tail[-2]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 1)
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(saved["model_state"])
    model.to(device)
    test_rows = _rows(manifest, "test")
    loader = DataLoader(_make_dataset(test_rows, "none", int(saved.get("image_size", 224))),
                        batch_size=batch_size, pin_memory=device.startswith("cuda"))
    labels, probabilities = _predict(model, loader, device)
    metrics = _scores(labels, probabilities, saved["threshold"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2) + "\n")
    _write_predictions(output.parent / "test_predictions.csv", test_rows, labels,
                       probabilities, saved["threshold"])
    return metrics
