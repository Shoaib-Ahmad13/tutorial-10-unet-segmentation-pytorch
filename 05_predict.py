"""
Predict a mask for new images with a trained U-Net
==================================================

Usage:
    python 05_predict.py --checkpoint outputs/own_data/my_dataset/best_model.pth --image photo.jpg
    python 05_predict.py --checkpoint ... --image img1.jpg img2.jpg --threshold 0.4

Saves for every image: the predicted mask (PNG, original size) and a figure
with input | probability map | mask | overlay.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageOps

from src.unet import build_unet
from src.utils import get_device, print_header
from src.visualization import overlay, save_figure


def parse_args():
    p = argparse.ArgumentParser(description="Segment new images with a trained U-Net")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--image", nargs="+", required=True)
    p.add_argument("--threshold", type=float, default=0.5)
    return p.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    device = get_device()
    ckpt_path = Path(args.checkpoint)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_unet(ckpt["config"]).to(device).eval()
    model.load_state_dict(ckpt["state_dict"])
    size = ckpt["img_size"]
    out_dir = ckpt_path.parent / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)

    print_header("U-Net prediction", width=50)
    for path in args.image:
        original = ImageOps.exif_transpose(Image.open(path)).convert("RGB")  # upright phone photos
        resized = original.resize((size, size), Image.BILINEAR)
        x = torch.from_numpy(np.asarray(resized, dtype=np.float32) / 255.0).permute(2, 0, 1)
        prob = torch.sigmoid(model(x.unsqueeze(0).to(device)))[0, 0].cpu()
        mask = (prob > args.threshold).float()

        # mask back at the original resolution
        mask_full = Image.fromarray((mask.numpy() * 255).astype(np.uint8)).resize(original.size, Image.NEAREST)
        mask_full.save(out_dir / f"{Path(path).stem}_mask.png")

        fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
        panels = [(np.asarray(original), None, "Input"), (prob.numpy(), "magma", "Probability"),
                  (np.asarray(mask_full), "gray", f"Mask (> {args.threshold})"),
                  (overlay(np.asarray(original) / 255.0, np.asarray(mask_full) / 255.0), None, "Overlay")]
        for ax, (im, cmap, title) in zip(axes, panels):
            ax.imshow(im, cmap=cmap)
            ax.set_title(title)
            ax.axis("off")
        fig.tight_layout()
        save_figure(fig, out_dir / f"{Path(path).stem}_prediction.png")
        print(f"  {Path(path).name}: object covers {mask.mean() * 100:.1f}% of the image")
    print(f"\nSaved in {out_dir}")


if __name__ == "__main__":
    main()
