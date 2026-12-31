"""Training / evaluation / prediction loops (the PyTorch version of model.fit,
model.evaluate and model.predict)."""

import copy
from pathlib import Path
from typing import Dict, Optional

import torch
from torch.utils.data import DataLoader

from .metrics import confusion_counts, metrics_from_counts


def run_epoch(model, loader, loss_fn, device, optimizer=None) -> Dict[str, float]:
    """One pass over `loader`. Trains if an optimizer is given, otherwise evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, n = 0.0, 0
    counts = {"tp": 0.0, "fp": 0.0, "fn": 0.0, "tn": 0.0}
    with torch.set_grad_enabled(training):
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            logits = model(images)
            loss = loss_fn(logits, masks)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * images.size(0)
            n += images.size(0)
            for k, v in confusion_counts(logits.detach(), masks).items():
                counts[k] += v
    return {"loss": total_loss / n, **metrics_from_counts(counts)}


def fit(model, train_loader: DataLoader, val_loader: DataLoader, loss_fn, device,
        epochs: int = 20, lr: float = 1e-4, weight_decay: float = 0.0, verbose: bool = True,
        checkpoint_path: Optional[Path] = None, checkpoint_extra: Optional[dict] = None):
    """Train with Adam (like the tutorial), keep the weights with the best validation IoU.

    Returns (model with best weights, history dict of lists).
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    keys = ["loss", "accuracy", "iou", "dice"]
    history = {"epoch": [], **{f"train_{k}": [] for k in keys}, **{f"val_{k}": [] for k in keys}}
    best_iou, best_state = -1.0, copy.deepcopy(model.state_dict())

    for epoch in range(1, epochs + 1):
        tr = run_epoch(model, train_loader, loss_fn, device, optimizer)
        va = run_epoch(model, val_loader, loss_fn, device)
        history["epoch"].append(epoch)
        for k in keys:
            history[f"train_{k}"].append(tr[k])
            history[f"val_{k}"].append(va[k])

        flag = ""
        if va["iou"] > best_iou:
            best_iou, best_state, flag = va["iou"], copy.deepcopy(model.state_dict()), "  <- best"
            if checkpoint_path is not None:
                torch.save({"state_dict": best_state, "val_iou": best_iou, "epoch": epoch,
                            **(checkpoint_extra or {})}, checkpoint_path)
        if verbose:
            print(f"Epoch {epoch:02d}/{epochs} | "
                  f"loss {tr['loss']:.4f} acc {tr['accuracy']:.4f} IoU {tr['iou']:.3f} | "
                  f"val_loss {va['loss']:.4f} val_acc {va['accuracy']:.4f} "
                  f"val_IoU {va['iou']:.3f} val_Dice {va['dice']:.3f}{flag}")

    model.load_state_dict(best_state)
    return model, history


@torch.no_grad()
def predict(model, images: torch.Tensor, device, batch_size: int = 8) -> torch.Tensor:
    """Return mask probabilities (N,1,H,W) in 0..1 (= keras model.predict)."""
    model.eval()
    outs = [torch.sigmoid(model(images[i:i + batch_size].to(device))).cpu()
            for i in range(0, len(images), batch_size)]
    return torch.cat(outs)
