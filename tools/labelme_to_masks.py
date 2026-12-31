"""
Convert LabelMe annotations (.json) into an images/ + masks/ dataset for U-Net.

LabelMe saves one .json file per image with the shapes you drew. U-Net needs a
mask image instead: white where the object is, black elsewhere.

    input folder (LabelMe):            output folder (for training):
        photo1.jpg                         images/photo1.jpg   (upright, resized)
        photo1.json        ----->          masks/photo1.png
        ...                                preview_masks.png   (check this!)

What it handles:
  * all LabelMe shape types: polygon, rectangle, oriented_rectangle (rotated box),
    circle, and any other shape with 3+ points
  * phone photos stored sideways with an EXIF "rotate" flag (LabelMe shows them
    upright, so the image is rotated the same way before the mask is drawn)
  * very large photos: resized so the longest side is --max-size (default 1024)

By default every labelled shape becomes "object" (binary segmentation).
Use --labels to keep only some label names, e.g. --labels "Blue Marker".

Usage:
    python tools/labelme_to_masks.py --input "path/to/labelme_folder" --output data/my_dataset
"""

import argparse
import base64
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

POINT_SHAPES = {"point", "line", "linestrip"}  # no area -> cannot form a mask


def load_upright_image(ann: dict, src: Path):
    """Open the image the annotation refers to, applying EXIF orientation like LabelMe does."""
    img_path = src / Path(ann.get("imagePath", "")).name
    if img_path.is_file():
        img = Image.open(img_path)
    elif ann.get("imageData"):
        img = Image.open(io.BytesIO(base64.b64decode(ann["imageData"])))
    else:
        return None, None
    return ImageOps.exif_transpose(img).convert("RGB"), img_path


def draw_mask(ann: dict, width: int, height: int, scale: float, keep_labels, stats: Counter):
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    for shape in ann.get("shapes", []):
        if keep_labels and shape.get("label") not in keep_labels:
            continue
        kind = shape.get("shape_type", "polygon")
        pts = [(x * scale, y * scale) for x, y in shape["points"]]
        if kind == "rectangle" and len(pts) == 2:
            (x1, y1), (x2, y2) = pts
            draw.rectangle([min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)], fill=255)
        elif kind == "circle" and len(pts) == 2:
            (cx, cy), (px, py) = pts
            r = ((px - cx) ** 2 + (py - cy) ** 2) ** 0.5
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
        elif kind not in POINT_SHAPES and len(pts) >= 3:
            draw.polygon(pts, fill=255)  # polygon, oriented_rectangle, ...
        else:
            stats[f"skipped_{kind}"] += 1
            continue
        stats[kind] += 1
    return mask


def save_preview(pairs, path: Path, n: int = 12):
    """Grid of image + red mask overlay, to check the masks line up."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pairs = pairs[:n]
    cols = 4
    rows = int(np.ceil(len(pairs) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, (img_file, mask_file) in zip(axes, pairs):
        img = np.asarray(Image.open(img_file).convert("RGB")).astype(np.float32) / 255
        m = np.asarray(Image.open(mask_file)) > 127
        img[m] = 0.5 * img[m] + 0.5 * np.array([1.0, 0.1, 0.1])
        ax.imshow(img)
        ax.set_title(f"{img_file.name}\nobject {m.mean() * 100:.1f}%", fontsize=8)
        ax.axis("off")
    for ax in axes[len(pairs):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="LabelMe JSON -> images/ + masks/ folders")
    p.add_argument("--input", required=True, help="Folder with images and LabelMe .json files")
    p.add_argument("--output", required=True, help="Dataset folder to create (images/ + masks/)")
    p.add_argument("--labels", nargs="*", default=None, help="Only use these label names")
    p.add_argument("--max-size", type=int, default=1024,
                   help="Resize so the longest side is at most this (0 = keep original size)")
    args = p.parse_args()

    src, out = Path(args.input), Path(args.output)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)

    stats, written, problems = Counter(), [], []
    json_files = sorted(src.glob("*.json"))
    if not json_files:
        raise SystemExit(f"No .json files found in {src}")

    for js in json_files:
        ann = json.loads(js.read_text(encoding="utf-8"))
        img, img_path = load_upright_image(ann, src)
        if img is None:
            problems.append(f"{js.name}: image not found")
            continue

        # The annotation was made on the upright image; check the sizes agree.
        aw, ah = ann.get("imageWidth"), ann.get("imageHeight")
        if aw and ah and (aw, ah) != img.size:
            problems.append(f"{js.name}: image is {img.size}, annotation says {(aw, ah)}")

        scale = 1.0
        if args.max_size and max(img.size) > args.max_size:
            scale = args.max_size / max(img.size)
            img = img.resize((round(img.width * scale), round(img.height * scale)), Image.BILINEAR)

        mask = draw_mask(ann, img.width, img.height, scale, args.labels, stats)
        if np.asarray(mask).max() == 0:
            problems.append(f"{js.name}: mask is empty (no usable shapes)")

        stem = img_path.stem if img_path else js.stem
        img_file, mask_file = out / "images" / f"{stem}.jpg", out / "masks" / f"{stem}.png"
        img.save(img_file, quality=92)
        mask.save(mask_file)
        written.append((img_file, mask_file))

    print(f"Converted {len(written)} / {len(json_files)} annotations -> {out}")
    print("Shapes used:", dict(stats))
    if written:
        save_preview(written, out / "preview_masks.png")
        print(f"Check the masks visually: {out / 'preview_masks.png'}")
    if problems:
        print(f"\n{len(problems)} problem(s):")
        for msg in problems:
            print("  -", msg)


if __name__ == "__main__":
    main()
