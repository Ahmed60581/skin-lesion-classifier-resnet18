"""ResNet-18 backbone, binary head, freeze stages and checkpointing."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

if TYPE_CHECKING:
    import pandas as pd

BACKBONE_NAME = "resnet18"
HEAD_LAYERS = ("fc",)


def build_model(pretrained: bool = True, dropout: float = 0.3) -> nn.Module:
    """ImageNet ResNet-18 with a one-logit head for benign versus malignant."""
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, 1))
    return model


def freeze_backbone(model: nn.Module) -> None:
    """Stage one: every parameter except the new head is frozen."""
    for name, parameter in model.named_parameters():
        parameter.requires_grad = name.split(".")[0] in HEAD_LAYERS


def unfreeze_backbone(model: nn.Module, keep_batch_norm_frozen: bool = True) -> None:
    """Stage two: the whole network trains, BatchNorm statistics stay as pretrained."""
    for parameter in model.parameters():
        parameter.requires_grad = True
    if keep_batch_norm_frozen:
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
                for parameter in module.parameters():
                    parameter.requires_grad = False


def build_optimizer(model: nn.Module, head_lr: float, backbone_lr: float | None = None, weight_decay: float = 1e-4) -> torch.optim.Optimizer:
    """AdamW with a separate, smaller learning rate for the pretrained trunk."""
    if backbone_lr is None:
        return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=head_lr, weight_decay=weight_decay)
    head = [p for name, p in model.named_parameters() if name.split(".")[0] in HEAD_LAYERS and p.requires_grad]
    trunk = [p for name, p in model.named_parameters() if name.split(".")[0] not in HEAD_LAYERS and p.requires_grad]
    return torch.optim.AdamW(
        [{"params": trunk, "lr": backbone_lr}, {"params": head, "lr": head_lr}],
        weight_decay=weight_decay,
    )


def pos_weight_from(frame: pd.DataFrame) -> torch.Tensor:
    """Weight for the positive class so the rare malignant label is not drowned out."""
    positives = int(frame["label"].sum())
    negatives = int(len(frame) - positives)
    return torch.tensor([negatives / max(positives, 1)], dtype=torch.float32)


def save_checkpoint(path: Path | str, model: nn.Module, threshold: float, meta: dict) -> Path:
    """Write weights plus everything inference needs to rebuild them."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "backbone": BACKBONE_NAME,
            "threshold": float(threshold),
            "img_size": int(meta["img_size"]),
            "class_names": list(meta["class_names"]),
            "metrics": meta.get("metrics", {}),
        },
        target,
    )
    return target


def load_checkpoint(path: Path | str, device: torch.device | str = "cpu") -> tuple[nn.Module, dict]:
    """Rebuild the model from a checkpoint and return it with the stored metadata."""
    blob = torch.load(Path(path), map_location=device, weights_only=False)
    model = build_model(pretrained=False)
    model.load_state_dict(blob["state_dict"])
    model.to(device).eval()
    meta = {key: blob[key] for key in ("threshold", "img_size", "class_names", "metrics") if key in blob}
    return model, meta
