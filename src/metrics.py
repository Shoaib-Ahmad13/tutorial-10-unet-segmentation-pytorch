"""Segmentation metrics and losses.

    pixel accuracy = correct pixels / all pixels      (tutorial's 'accuracy')
    IoU  (Jaccard) = |P ∩ T| / |P ∪ T|                = TP / (TP + FP + FN)
    Dice (F1)      = 2|P ∩ T| / (|P| + |T|)           = 2TP / (2TP + FP + FN)

Pixel accuracy can be misleading when the object is small: predicting "all
background" already scores high. IoU and Dice only count the object pixels,
so they are the standard metrics for segmentation.
"""

from typing import Dict

import torch
import torch.nn as nn


@torch.no_grad()
def confusion_counts(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> Dict[str, float]:
    """TP / FP / FN / TN pixel counts for a batch."""
    preds = (torch.sigmoid(logits) > threshold).float()
    tp = (preds * targets).sum().item()
    fp = (preds * (1 - targets)).sum().item()
    fn = ((1 - preds) * targets).sum().item()
    tn = ((1 - preds) * (1 - targets)).sum().item()
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def metrics_from_counts(c: Dict[str, float], eps: float = 1e-7) -> Dict[str, float]:
    total = c["tp"] + c["fp"] + c["fn"] + c["tn"]
    return {
        "accuracy": (c["tp"] + c["tn"]) / max(total, eps),
        "iou": (c["tp"] + eps) / (c["tp"] + c["fp"] + c["fn"] + eps),
        "dice": (2 * c["tp"] + eps) / (2 * c["tp"] + c["fp"] + c["fn"] + eps),
        "precision": (c["tp"] + eps) / (c["tp"] + c["fp"] + eps),
        "recall": (c["tp"] + eps) / (c["tp"] + c["fn"] + eps),
    }


class DiceLoss(nn.Module):
    """1 - soft Dice. Works directly on the overlap, good for small objects."""

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        dims = (1, 2, 3)
        inter = (probs * targets).sum(dims)
        union = probs.sum(dims) + targets.sum(dims)
        return (1 - (2 * inter + self.smooth) / (union + self.smooth)).mean()


class BCEDiceLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce, self.dice = nn.BCEWithLogitsLoss(), DiceLoss()

    def forward(self, logits, targets):
        return self.bce(logits, targets) + self.dice(logits, targets)


def get_loss(name: str) -> nn.Module:
    """'bce' = binary cross-entropy (tutorial), 'dice', or 'bce_dice'.

    BCEWithLogitsLoss = sigmoid + binary_crossentropy in one numerically stable step.
    """
    losses = {"bce": nn.BCEWithLogitsLoss, "dice": DiceLoss, "bce_dice": BCEDiceLoss}
    if name not in losses:
        raise ValueError(f"loss must be one of {list(losses)}")
    return losses[name]()


def iou_per_image(probs: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """IoU of every image, from predicted probabilities (0..1) - used for per-sample scores."""
    preds = (probs > threshold).float()
    inter = (preds * targets).sum((1, 2, 3))
    union = ((preds + targets) > 0).float().sum((1, 2, 3))
    return torch.where(union > 0, inter / union.clamp(min=1), torch.ones_like(union))

