"""
Generate a labelled segmentation dataset (images + masks) to TEST the pipeline
before your own labelling is finished.

Unlike the tutorial's black/white rectangles, these images have textured,
coloured backgrounds, several objects (ellipses, polygons, blobs), random
colours, noise and blur - closer to a real "my own data" dataset.

Output (same layout your own data must use):
    data/shapes/
        images/  shape_000.jpg ...
        masks/   shape_000.png ...   (white = object, black = background)

Usage:
    python tools/make_shapes_dataset.py
    python tools/make_shapes_dataset.py --num-images 150 --size 256 --out data/shapes
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def textured_background(rng, size):
    base = rng.integers(40, 220, size=3).astype(np.float32)
    yy, xx = np.mgrid[0:size, 0:size] / size
    gradient = (rng.uniform(-60, 60) * xx + rng.uniform(-60, 60) * yy)[..., None]
    noise = rng.normal(0, 18, (size, size, 3))
    img = np.clip(base + gradient + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(img).filter(ImageFilter.GaussianBlur(1.2))


def random_polygon(rng, cx, cy, r, n_points):
    angles = np.sort(rng.uniform(0, 2 * np.pi, n_points))
    radii = r * rng.uniform(0.6, 1.0, n_points)
    return [(float(cx + rr * np.cos(a)), float(cy + rr * np.sin(a))) for a, rr in zip(angles, radii)]


def make_sample(rng, size):
    img = textured_background(rng, size)
    mask = Image.new("L", (size, size), 0)
    d_img, d_mask = ImageDraw.Draw(img), ImageDraw.Draw(mask)
    for _ in range(rng.integers(1, 4)):
        r = rng.uniform(size * 0.08, size * 0.22)
        cx, cy = rng.uniform(r, size - r, 2)
        color = tuple(int(c) for c in rng.integers(0, 256, 3))
        kind = rng.integers(3)
        if kind == 0:  # ellipse
            rx, ry = r, r * rng.uniform(0.5, 1.0)
            box = [cx - rx, cy - ry, cx + rx, cy + ry]
            d_img.ellipse(box, fill=color)
            d_mask.ellipse(box, fill=255)
        else:          # convex-ish polygon (kind 1) or irregular blob (kind 2)
            pts = random_polygon(rng, cx, cy, r, 5 if kind == 1 else 12)
            d_img.polygon(pts, fill=color)
            d_mask.polygon(pts, fill=255)
    arr = np.asarray(img).astype(np.float32) + rng.normal(0, 8, (size, size, 3))
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return img, mask


def main():
    p = argparse.ArgumentParser(description="Create a synthetic image/mask segmentation dataset")
    p.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data" / "shapes"))
    p.add_argument("--num-images", type=int, default=150)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    for i in range(args.num_images):
        img, mask = make_sample(rng, args.size)
        img.save(out / "images" / f"shape_{i:03d}.jpg", quality=92)
        mask.save(out / "masks" / f"shape_{i:03d}.png")
    print(f"Created {args.num_images} image/mask pairs in {out}")


if __name__ == "__main__":
    main()
