"""Two-stage training, per-epoch validation, threshold tuning and one test pass."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from torch import nn

from src.data import CLASS_NAMES, describe_splits, make_loaders
from src.model import (
    build_model,
    build_optimizer,
    freeze_backbone,
    load_checkpoint,
    pos_weight_from,
    save_checkpoint,
    unfreeze_backbone,
)


def evaluate(model: nn.Module, loader, criterion: nn.Module, device: torch.device) -> tuple[np.ndarray, np.ndarray, float]:
    """Return probabilities, labels and mean loss over a loader."""
    model.eval()
    probabilities, labels, total, count = [], [], 0.0, 0
    with torch.no_grad():
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)
            logits = model(images).squeeze(1)
            total += float(criterion(logits, targets).item()) * len(targets)
            count += len(targets)
            probabilities.append(torch.sigmoid(logits).cpu().numpy())
            labels.append(targets.cpu().numpy())
    return np.concatenate(probabilities), np.concatenate(labels), total / max(count, 1)


def train_one_epoch(model: nn.Module, loader, criterion: nn.Module, optimizer, device: torch.device) -> float:
    """One pass over the training loader, returning the mean loss."""
    model.train()
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d) and not any(p.requires_grad for p in module.parameters()):
            module.eval()
    total, count = 0.0, 0
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(images).squeeze(1), targets)
        loss.backward()
        optimizer.step()
        total += float(loss.item()) * len(targets)
        count += len(targets)
    return total / max(count, 1)


def tune_threshold(labels: np.ndarray, probabilities: np.ndarray) -> tuple[float, float]:
    """Pick the decision threshold that maximises F1 on the validation split."""
    best_threshold, best_f1 = 0.5, -1.0
    for threshold in np.arange(0.05, 0.96, 0.01):
        score = f1_score(labels, (probabilities >= threshold).astype(int), zero_division=0)
        if score > best_f1:
            best_threshold, best_f1 = float(threshold), float(score)
    return round(best_threshold, 2), round(best_f1, 4)


def classification_metrics(labels: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict:
    """Every number the README table needs, computed at the tuned threshold."""
    predictions = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    return {
        "accuracy": round(float(accuracy_score(labels, predictions)), 4),
        "precision": round(float(precision_score(labels, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(labels, predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(labels, predictions, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(labels, probabilities)), 4),
        "threshold": float(threshold),
        "confusion_matrix": {"tn": int(matrix[0, 0]), "fp": int(matrix[0, 1]), "fn": int(matrix[1, 0]), "tp": int(matrix[1, 1])},
        "n_test": int(len(labels)),
        "class_names": list(CLASS_NAMES),
    }


def run_stage(
    model: nn.Module,
    loaders: dict,
    criterion: nn.Module,
    optimizer,
    scheduler,
    device: torch.device,
    epochs: int,
    stage: str,
    checkpoint: Path,
    best_auc: float,
    meta: dict,
    deadline: float | None = None,
) -> tuple[float, float]:
    """Train for a fixed number of epochs, keeping the checkpoint with the best val AUC."""
    best_threshold = 0.5
    for epoch in range(1, epochs + 1):
        started = time.time()
        train_loss = train_one_epoch(model, loaders["train"], criterion, optimizer, device)
        probabilities, labels, val_loss = evaluate(model, loaders["val"], criterion, device)
        val_auc = float(roc_auc_score(labels, probabilities))
        scheduler.step()
        if val_auc > best_auc:
            best_auc = val_auc
            best_threshold, _ = tune_threshold(labels, probabilities)
            save_checkpoint(checkpoint, model, best_threshold, meta)
        print(
            f"[{stage}] epoch {epoch}/{epochs} "
            f"train_loss {train_loss:.4f} val_loss {val_loss:.4f} val_auc {val_auc:.4f} "
            f"best_auc {best_auc:.4f} {time.time() - started:.0f}s",
            flush=True,
        )
        if deadline is not None and time.time() > deadline:
            print(f"[{stage}] time limit reached, stopping after epoch {epoch}", flush=True)
            break
    return best_auc, best_threshold


def run_training(
    data_dir: str = "data",
    img_size: int = 224,
    batch_size: int = 64,
    head_epochs: int = 3,
    finetune_epochs: int = 7,
    head_lr: float = 1e-3,
    backbone_lr: float = 1e-4,
    num_workers: int = 2,
    checkpoint: str = "checkpoints/resnet18_ham10000.pt",
    metrics_path: str = "metrics.json",
    time_limit_minutes: float = 0.0,
    seed: int = 42,
) -> dict:
    """Run both stages, tune the threshold on validation, then test exactly once."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = make_loaders(data_dir, img_size, batch_size, num_workers)
    loaders, splits = bundle["loaders"], bundle["splits"]
    print(json.dumps(describe_splits(splits), indent=2), flush=True)

    model = build_model().to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_from(splits["train"]).to(device))
    meta = {"img_size": img_size, "class_names": CLASS_NAMES, "metrics": {}}
    deadline = time.time() + time_limit_minutes * 60 if time_limit_minutes else None

    freeze_backbone(model)
    optimizer = build_optimizer(model, head_lr=head_lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(head_epochs, 1))
    best_auc, threshold = run_stage(
        model, loaders, criterion, optimizer, scheduler, device, head_epochs, "head", Path(checkpoint), 0.0, meta, deadline
    )

    unfreeze_backbone(model)
    optimizer = build_optimizer(model, head_lr=head_lr, backbone_lr=backbone_lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(finetune_epochs, 1), eta_min=1e-6)
    best_auc, threshold = run_stage(
        model, loaders, criterion, optimizer, scheduler, device, finetune_epochs, "finetune", Path(checkpoint), best_auc, meta, deadline
    )

    best_model, _meta = load_checkpoint(checkpoint, device)
    val_probabilities, val_labels, _ = evaluate(best_model, loaders["val"], criterion, device)
    threshold, val_f1 = tune_threshold(val_labels, val_probabilities)
    test_probabilities, test_labels, _ = evaluate(best_model, loaders["test"], criterion, device)
    metrics = classification_metrics(test_labels, test_probabilities, threshold)
    metrics["val_f1"] = val_f1
    metrics["best_val_auc"] = round(float(best_auc), 4)
    save_checkpoint(checkpoint, best_model, threshold, {"img_size": img_size, "class_names": CLASS_NAMES, "metrics": metrics})
    Path(metrics_path).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)
    return metrics


def main() -> None:
    """Command line entry point: python -m src.train."""
    parser = argparse.ArgumentParser(description="Train ResNet-18 on HAM10000.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--head-epochs", type=int, default=3)
    parser.add_argument("--finetune-epochs", type=int, default=7)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--backbone-lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--checkpoint", default="checkpoints/resnet18_ham10000.pt")
    parser.add_argument("--metrics", default="metrics.json")
    parser.add_argument("--time-limit", type=float, default=0.0, help="minutes, 0 disables")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_training(
        data_dir=args.data_dir,
        img_size=args.img_size,
        batch_size=args.batch_size,
        head_epochs=args.head_epochs,
        finetune_epochs=args.finetune_epochs,
        head_lr=args.head_lr,
        backbone_lr=args.backbone_lr,
        num_workers=args.num_workers,
        checkpoint=args.checkpoint,
        metrics_path=args.metrics,
        time_limit_minutes=args.time_limit,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
