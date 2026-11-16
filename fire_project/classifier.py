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
    return {"threshold": threshold, "accuracy": accuracy_score(truth, prediction),
            "precision": precision_score(truth, prediction, zero_division=0),
            "recall": recall_score(truth, prediction, zero_division=0),
            "f1": f1_score(truth, prediction, zero_division=0),
            "roc_auc": roc_auc_score(truth, probability) if len(set(truth)) == 2 else None,
            "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
            "n_images": len(truth)}


def _best_threshold(labels, probabilities) -> float:
    # Optimize F2 on validation only; recall is weighted twice as much as precision.
    best = (-1.0, 0.5)
    for step in range(5, 96):
        threshold = step / 100
        metric = _scores(labels, probabilities, threshold)
        p, r = metric["precision"], metric["recall"]
        f2 = 5 * p * r / (4 * p + r) if 4 * p + r else 0.0
        if f2 > best[0]:
            best = (f2, threshold)
    return best[1]


def _make_dataset(rows, augment: bool):
    _, torch, Image, *_, Dataset, models, transforms = _dependencies()
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        *( [transforms.RandomHorizontalFlip(), transforms.ColorJitter(brightness=0.2, contrast=0.2)] if augment else [] ),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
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


def train(manifest: Path, output: Path, epochs: int = 10, batch_size: int = 32,
          learning_rate: float = 1e-4, seed: int = 42, device: str | None = None) -> dict:
    _, torch, *tail = _dependencies()
    DataLoader, models = tail[-4], tail[-2]
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    random.seed(seed)
    torch.manual_seed(seed)
    train_rows = _rows(manifest, "train")
    val_rows = _rows(manifest, "val")
    positives = sum(int(row["fire"]) for row in train_rows)
    if positives == 0 or positives == len(train_rows):
        raise ValueError("Training split needs both fire and no-fire images")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = torch.nn.Linear(model.fc.in_features, 1)
    model.to(device)
    train_loader = DataLoader(_make_dataset(train_rows, True), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(_make_dataset(val_rows, False), batch_size=batch_size)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(len(train_rows) - positives) / positives], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    output.mkdir(parents=True, exist_ok=True)
    history = []
    best_f2 = -1.0
    best_metrics = None
    for epoch in range(1, epochs + 1):
        model.train()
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
        p, r = metrics["precision"], metrics["recall"]
        f2 = 5 * p * r / (4 * p + r) if 4 * p + r else 0.0
        history.append({"epoch": epoch, "train_loss": loss_sum / len(train_rows), "val_f2": f2,
                        **{key: value for key, value in metrics.items() if key not in ("confusion_matrix", "n_images")}})
        print(f"epoch {epoch}/{epochs}: loss={history[-1]['train_loss']:.4f} val_f2={f2:.4f}")
        if f2 > best_f2:
            best_f2, best_metrics = f2, metrics
            torch.save({"model_state": model.state_dict(), "threshold": threshold,
                        "epoch": epoch, "seed": seed}, output / "best.pt")
    with (output / "history.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    (output / "validation_metrics.json").write_text(json.dumps(best_metrics, indent=2) + "\n")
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
    loader = DataLoader(_make_dataset(_rows(manifest, "test"), False), batch_size=batch_size)
    labels, probabilities = _predict(model, loader, device)
    metrics = _scores(labels, probabilities, saved["threshold"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics
