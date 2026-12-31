"""Plots: input / true mask / predicted mask, training curves, comparisons."""

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")  # save to files (works without a display)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PALETTE = ["#2a6fdb", "#e8553e", "#1fa774", "#f0a30a", "#8e5bd6", "#14a3b8", "#e04f9c", "#4b5563"]


def _img(t):
    """Tensor (3,H,W)/(1,H,W) or array -> displayable numpy array."""
    if hasattr(t, "permute"):
        t = t.detach().cpu()
        t = t.permute(1, 2, 0).numpy() if t.shape[0] == 3 else t.squeeze(0).numpy()
    return np.asarray(t)


def overlay(image, mask, color=(1.0, 0.25, 0.2), alpha: float = 0.45):
    """Image with the mask painted on top in a transparent colour."""
    img = _img(image).astype(np.float32)
    m = _img(mask) > 0.5
    out = img.copy()
    out[m] = (1 - alpha) * img[m] + alpha * np.array(color)
    return out


def save_figure(fig, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure -> {path}")


def plot_samples(images, true_masks, pred_probs, save_path, n: int = 3, threshold: float = 0.5,
                 scores: Optional[Sequence[float]] = None, titles: Optional[List[str]] = None):
    """Rows of: Input Image | True Mask | Predicted Mask | Overlay (like the tutorial's plot_sample)."""
    n = min(n, len(images))
    fig, axes = plt.subplots(n, 4, figsize=(13, 3.3 * n))
    axes = np.atleast_2d(axes)
    for i in range(n):
        pred = (pred_probs[i] > threshold).float()
        name = f"{titles[i]}: " if titles else ""
        panels = [(_img(images[i]), None, f"{name}Input Image"),
                  (_img(true_masks[i]), "gray", "True Mask"),
                  (_img(pred), "gray", "Predicted Mask" + (f" (IoU {scores[i]:.2f})" if scores is not None else "")),
                  (overlay(images[i], pred), None, "Overlay")]
        for ax, (im, cmap, title) in zip(axes[i], panels):
            ax.imshow(im, cmap=cmap, vmin=0, vmax=1)
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    fig.tight_layout()
    save_figure(fig, save_path)


def plot_history(history: Dict[str, list], save_path, title: str = ""):
    """Loss, pixel accuracy and IoU for train / validation."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, key, label in zip(axes, ["loss", "accuracy", "iou"], ["Loss", "Pixel accuracy", "IoU"]):
        ax.plot(history["epoch"], history[f"train_{key}"], "o-", ms=3, label="train", color=PALETTE[0])
        ax.plot(history["epoch"], history[f"val_{key}"], "o-", ms=3, label="validation", color=PALETTE[1])
        ax.set_title(label)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend()
        ax.spines[["top", "right"]].set_visible(False)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    save_figure(fig, save_path)


def plot_multi_history(histories: Dict[str, Dict[str, list]], save_path, title: str = ""):
    """Compare several runs: validation loss and validation IoU per epoch."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for i, (name, h) in enumerate(histories.items()):
        c = PALETTE[i % len(PALETTE)]
        axes[0].plot(h["epoch"], h["train_loss"], "-", color=c, label=name)
        axes[1].plot(h["epoch"], h["val_loss"], "-", color=c, label=name)
        axes[2].plot(h["epoch"], h["val_iou"], "-", color=c, label=name)
    for ax, t in zip(axes, ["Training loss", "Validation loss", "Validation IoU"]):
        ax.set_title(t)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yscale("log")
    axes[1].set_yscale("log")
    axes[2].set_ylim(0, 1)
    axes[2].legend(fontsize=8)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    save_figure(fig, save_path)


def plot_prediction_grid(images, true_masks, preds_by_run: Dict[str, "np.ndarray"], save_path,
                         n: int = 3, threshold: float = 0.5):
    """Columns: input, true mask, then the predicted mask of every run."""
    cols = 2 + len(preds_by_run)
    n = min(n, len(images))
    fig, axes = plt.subplots(n, cols, figsize=(2.6 * cols, 2.7 * n))
    axes = np.atleast_2d(axes)
    for i in range(n):
        axes[i, 0].imshow(_img(images[i]))
        axes[i, 1].imshow(_img(true_masks[i]), cmap="gray", vmin=0, vmax=1)
        for j, (name, preds) in enumerate(preds_by_run.items(), start=2):
            axes[i, j].imshow(_img((preds[i] > threshold).float()), cmap="gray", vmin=0, vmax=1)
            if i == 0:
                axes[i, j].set_title(name, fontsize=9)
        if i == 0:
            axes[i, 0].set_title("Input", fontsize=9)
            axes[i, 1].set_title("True mask", fontsize=9)
        for ax in axes[i]:
            ax.axis("off")
    fig.tight_layout()
    save_figure(fig, save_path)


def plot_bars(names, metrics: Dict[str, Sequence[float]], save_path):
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.5 * len(metrics), 4))
    axes = np.atleast_1d(axes)
    for ax, (title, values) in zip(axes, metrics.items()):
        ax.bar(names, values, color=PALETTE[0])
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=25)
        for x, v in enumerate(values):
            ax.text(x, v, f"{v:.3f}" if v < 10 else f"{v:.0f}", ha="center", va="bottom", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save_figure(fig, save_path)
