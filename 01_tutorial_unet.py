"""
Tutorial 10: Segmentation using U-Net (Custom Model)
====================================================

PyTorch version of the tutorial steps:

    Step 1 - Import libraries
    Step 2 - Prepare the dataset (synthetic: white rectangles + masks)
    Step 3 - Define the U-Net model           (src/unet.py)
    Step 4 - Train the model                  (80 train / 20 validation, Adam 1e-4, 20 epochs)
    Step 5 - Evaluate the model               (loss, pixel accuracy, IoU, Dice)
    Step 6 - Visualise predictions            (input / true mask / predicted mask)

Usage:
    python 01_tutorial_unet.py
    python 01_tutorial_unet.py --epochs 30 --lr 1e-3
"""

# --------------------------------------------------------------------------- #
# Step 1 - Import libraries
# --------------------------------------------------------------------------- #
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchinfo import summary

from src.data import SegmentationDataset, create_sample_data, numpy_to_tensors
from src.engine import fit, predict, run_epoch
from src.metrics import get_loss, iou_per_image
from src.unet import UNet
from src.utils import get_device, print_header, set_seed
from src.visualization import plot_history, plot_samples

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs" / "tutorial"


def parse_args():
    p = argparse.ArgumentParser(description="U-Net on the tutorial's synthetic dataset")
    p.add_argument("--img-size", type=int, default=128)
    p.add_argument("--num-samples", type=int, default=100)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    print_header("Tutorial 10: U-Net segmentation (custom model)")
    print(f"Device: {device}")

    # ----------------------------------------------------------------------- #
    # Step 2 - Prepare the dataset
    # ----------------------------------------------------------------------- #
    images, masks = create_sample_data(img_size=args.img_size, num_samples=args.num_samples,
                                       seed=args.seed)
    print(f"Images: {images.shape}  Masks: {masks.shape}  "
          f"(object pixels: {masks.mean() * 100:.1f}%)")
    x, y = numpy_to_tensors(images, masks)  # PyTorch uses channels-first: (N, C, H, W)

    # Split data into training and validation sets (first 80 / last 20)
    n_train = int(0.8 * len(x))
    train_images, val_images = x[:n_train], x[n_train:]
    train_masks, val_masks = y[:n_train], y[n_train:]
    train_loader = DataLoader(SegmentationDataset(train_images, train_masks),
                              batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(SegmentationDataset(val_images, val_masks), batch_size=args.batch_size)

    # ----------------------------------------------------------------------- #
    # Step 3 - Define the U-Net model and print the summary
    # ----------------------------------------------------------------------- #
    model = UNet(in_channels=3, out_channels=1, base_filters=64, depth=2).to(device)
    print_header("Model summary")
    summary(model, input_size=(1, 3, args.img_size, args.img_size), depth=3,
            col_names=("output_size", "num_params"), device=device)

    # ----------------------------------------------------------------------- #
    # Step 4 - Train (Adam lr=1e-4, binary cross-entropy, batch 8, 20 epochs)
    # ----------------------------------------------------------------------- #
    print_header("Training")
    loss_fn = get_loss("bce")
    model, history = fit(model, train_loader, val_loader, loss_fn, device,
                         epochs=args.epochs, lr=args.lr)

    # ----------------------------------------------------------------------- #
    # Step 5 - Evaluate the model on validation data
    # ----------------------------------------------------------------------- #
    print_header("Evaluation")
    val = run_epoch(model, val_loader, loss_fn, device)
    print(f"Validation Loss: {val['loss']:.4f}, Validation Accuracy: {val['accuracy']:.4f}")
    print(f"Validation IoU : {val['iou']:.4f}, Validation Dice    : {val['dice']:.4f}")

    # ----------------------------------------------------------------------- #
    # Step 6 - Visualise predictions
    # ----------------------------------------------------------------------- #
    pred_masks = predict(model, val_images, device)
    scores = iou_per_image(pred_masks, val_masks)
    plot_samples(val_images, val_masks, pred_masks, OUTPUT_DIR / "predictions.png", n=3,
                 scores=scores.tolist())
    plot_history(history, OUTPUT_DIR / "training_curves.png", "U-Net on synthetic rectangles")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(),
                "config": {"in_channels": 3, "out_channels": 1, "base_filters": 64, "depth": 2},
                "img_size": args.img_size}, OUTPUT_DIR / "unet_synthetic.pth")
    print(f"Model saved -> {OUTPUT_DIR / 'unet_synthetic.pth'}")

    print_header("Interpretation")
    print("* Pixel accuracy can be misleading: ~74% of pixels are background, so a model\n"
          "  that predicts 'all background' already scores 0.74. IoU / Dice measure only\n"
          "  the object pixels and show the real quality of the mask.\n"
          "* The encoder (Conv + MaxPool) learns WHAT is in the image, the decoder\n"
          "  (UpSampling) restores WHERE it is, and the skip connections (concatenate)\n"
          "  bring back the sharp edges lost by pooling.")


if __name__ == "__main__":
    main()
