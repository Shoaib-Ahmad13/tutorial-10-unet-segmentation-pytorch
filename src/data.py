"""Datasets for binary segmentation.

* create_sample_data   - the tutorial's synthetic dataset (white rectangle on
                         black, mask = the rectangle).
* load_folder_dataset  - your own labelled data:
                             my_dataset/images/xxx.jpg
                             my_dataset/masks/xxx.png   (white/non-zero = object)
* SegmentationDataset  - wraps image/mask tensors, with optional augmentation.

All images are returned as float tensors [3, H, W] in 0..1 and masks as
float tensors [1, H, W] with values 0 or 1.
"""

import random
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


# --------------------------------------------------------------------------- #
# Tutorial synthetic data
# --------------------------------------------------------------------------- #
def create_sample_data(img_size: int = 128, num_samples: int = 100, seed: Optional[int] = 42
                       ) -> Tuple[np.ndarray, np.ndarray]:
    """Create synthetic images and masks (same logic as the tutorial).

    Returns:
        images (N, H, W, 3) float32 in [0, 1], masks (N, H, W, 1) uint8 in {0, 1}
    """
    rng = np.random.default_rng(seed)
    images, masks = [], []
    for _ in range(num_samples):
        img = np.zeros((img_size, img_size, 3), dtype=np.uint8)
        mask = np.zeros((img_size, img_size, 1), dtype=np.uint8)
        # Add a random rectangle
        x1, y1, x2, y2 = rng.integers(0, img_size // 3, 4)
        x2, y2 = x2 + img_size // 2, y2 + img_size // 2
        x_lo, x_hi = sorted((int(x1), int(x2)))
        y_lo, y_hi = sorted((int(y1), int(y2)))
        img[y_lo:y_hi + 1, x_lo:x_hi + 1] = 255   # filled white rectangle (cv2.rectangle, -1)
        mask[y_lo:y_hi + 1, x_lo:x_hi + 1] = 1
        images.append(img)
        masks.append(mask)
    return np.array(images, dtype=np.float32) / 255.0, np.array(masks)  # normalise to [0, 1]


def numpy_to_tensors(images: np.ndarray, masks: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
    """(N,H,W,3) / (N,H,W,1) numpy -> (N,3,H,W) / (N,1,H,W) float tensors (channels-first)."""
    x = torch.from_numpy(np.ascontiguousarray(images)).float().permute(0, 3, 1, 2)
    y = torch.from_numpy(np.ascontiguousarray(masks)).float().permute(0, 3, 1, 2)
    return x, y


# --------------------------------------------------------------------------- #
# Your own labelled data
# --------------------------------------------------------------------------- #
def find_image_mask_pairs(root) -> List[Tuple[Path, Path]]:
    """Match images/<name>.* with masks/<name>.* (also accepts <name>_mask.*)."""
    root = Path(root)
    img_dir, mask_dir = root / "images", root / "masks"
    if not img_dir.is_dir() or not mask_dir.is_dir():
        raise FileNotFoundError(
            f"Expected '{img_dir}' and '{mask_dir}' folders. See docs/LABELLING_GUIDE.md.")
    masks = {}
    for m in mask_dir.iterdir():
        if m.suffix.lower() in IMAGE_EXTENSIONS:
            stem = m.stem[:-5] if m.stem.endswith("_mask") else m.stem
            masks[stem] = m
    pairs = [(p, masks[p.stem]) for p in sorted(img_dir.iterdir())
             if p.suffix.lower() in IMAGE_EXTENSIONS and p.stem in masks]
    if not pairs:
        raise FileNotFoundError(f"No image/mask pairs with matching names found in {root}")
    return pairs


def load_image_and_mask(img_path, mask_path, img_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load, resize to img_size x img_size and convert to tensors."""
    # exif_transpose: phone photos are often stored sideways with a "rotate" flag
    img = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
    mask = Image.open(mask_path).convert("L")
    if img.size != mask.size:
        raise ValueError(f"{Path(img_path).name}: image {img.size} and mask {mask.size} differ in size "
                         "(rotated photo?). Re-create the masks with tools/labelme_to_masks.py.")
    img = img.resize((img_size, img_size), Image.BILINEAR)
    mask = mask.resize((img_size, img_size), Image.NEAREST)
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
    y = torch.from_numpy((np.asarray(mask) > 127).astype(np.float32)
                         if np.asarray(mask).max() > 1 else
                         (np.asarray(mask) > 0).astype(np.float32)).unsqueeze(0)
    return x, y


def load_folder_dataset(root, img_size: int = 128) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    """Load every image/mask pair of a folder into memory.

    Masks may be 0/255 (black/white PNG) or 0/1 (e.g. Roboflow / CVAT class-id masks);
    every non-background pixel becomes 1.
    """
    pairs = find_image_mask_pairs(root)
    xs, ys = zip(*(load_image_and_mask(i, m, img_size) for i, m in pairs))
    return torch.stack(xs), torch.stack(ys), [p[0].name for p in pairs]


def train_val_split(n: int, val_ratio: float = 0.2, seed: int = 42) -> Tuple[List[int], List[int]]:
    """Reproducible random split of indices 0..n-1."""
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    n_val = max(1, int(round(n * val_ratio)))
    return sorted(idx[n_val:]), sorted(idx[:n_val])


def get_data(data_dir: Optional[str], img_size: int, num_samples: int = 100, seed: int = 42):
    """Synthetic tutorial data when data_dir is None, otherwise your labelled folder.

    Returns images (N,3,H,W), masks (N,1,H,W), names, description.
    """
    if data_dir is None:
        images, masks = create_sample_data(img_size, num_samples, seed)
        x, y = numpy_to_tensors(images, masks)
        return x, y, [f"synthetic_{i:03d}" for i in range(len(x))], "synthetic rectangles"
    x, y, names = load_folder_dataset(data_dir, img_size)
    return x, y, names, f"folder '{data_dir}'"


# --------------------------------------------------------------------------- #
# PyTorch Dataset with simple augmentation
# --------------------------------------------------------------------------- #
class SegmentationDataset(Dataset):
    """Image/mask tensors with optional flips and brightness jitter (applied to both)."""

    def __init__(self, images: torch.Tensor, masks: torch.Tensor, augment: bool = False):
        self.images, self.masks, self.augment = images, masks, augment

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        x, y = self.images[idx], self.masks[idx]
        if self.augment:
            if random.random() < 0.5:  # horizontal flip
                x, y = x.flip(-1), y.flip(-1)
            if random.random() < 0.5:  # vertical flip
                x, y = x.flip(-2), y.flip(-2)
            x = (x * random.uniform(0.8, 1.2)).clamp(0, 1)  # brightness (image only)
        return x, y


def train_val_test_split(n: int, val_ratio: float = 0.1, test_ratio: float = 0.2, seed: int = 42
                         ) -> Tuple[List[int], List[int], List[int]]:
    """Reproducible train / validation / test split.

    The test images are exactly the held-out 20 % of train_val_split (same seed), so results stay comparable;
    the validation images are taken from the remaining training images and are used ONLY to choose the best
    epoch. The test images are never seen during training or model selection.
    """
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    n_test = max(1, int(round(n * test_ratio)))
    n_val = max(1, int(round(n * val_ratio)))
    test, val, train = idx[:n_test], idx[n_test:n_test + n_val], idx[n_test + n_val:]
    return sorted(train), sorted(val), sorted(test)


def make_loaders_3way(images: torch.Tensor, masks: torch.Tensor, val_ratio: float = 0.1,
                      test_ratio: float = 0.2, batch_size: int = 8, augment: bool = False, seed: int = 42):
    """Train / validation / test DataLoaders.

    Returns a dict with train_loader, val_loader, test_loader, test_images, test_masks, test_idx.
    """
    from torch.utils.data import DataLoader

    train_idx, val_idx, test_idx = train_val_test_split(len(images), val_ratio, test_ratio, seed)
    generator = torch.Generator().manual_seed(seed)
    return {
        "train_loader": DataLoader(SegmentationDataset(images[train_idx], masks[train_idx], augment=augment),
                                   batch_size=batch_size, shuffle=True, generator=generator),
        "val_loader": DataLoader(SegmentationDataset(images[val_idx], masks[val_idx]), batch_size=batch_size),
        "test_loader": DataLoader(SegmentationDataset(images[test_idx], masks[test_idx]), batch_size=batch_size),
        "test_images": images[test_idx], "test_masks": masks[test_idx], "test_idx": test_idx,
        "n_train": len(train_idx),
    }


def make_loaders(images: torch.Tensor, masks: torch.Tensor, val_ratio: float = 0.2,
                 batch_size: int = 8, augment: bool = False, seed: int = 42):
    """Split into train/validation and wrap in DataLoaders.

    Returns train_loader, val_loader, val_images, val_masks, val_indices.
    """
    from torch.utils.data import DataLoader

    train_idx, val_idx = train_val_split(len(images), val_ratio, seed)
    train_ds = SegmentationDataset(images[train_idx], masks[train_idx], augment=augment)
    val_ds = SegmentationDataset(images[val_idx], masks[val_idx])
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val_ds, batch_size=batch_size)
    return train_loader, val_loader, images[val_idx], masks[val_idx], val_idx
