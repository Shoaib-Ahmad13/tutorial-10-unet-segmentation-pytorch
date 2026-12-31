"""
Task 2: Test Your Data on the Model and Change the Layers
=========================================================

Trains several U-Net variants on the same data and compares them:

    tutorial      depth 2, 64 filters, UpSampling           (the tutorial model)
    tutorial_bn   tutorial + BatchNorm after every conv
    shallow       depth 1, 64 filters, BatchNorm
    deeper        depth 3, 32 filters, BatchNorm
    deepest       depth 4, 16 filters, BatchNorm
    transpose     depth 3, 32 filters, BatchNorm, ConvTranspose2d instead of UpSampling

Usage:
    python 03_task_change_layers.py                                 # tutorial synthetic data
    python 03_task_change_layers.py --data-dir data/my_dataset      # your own labelled data
    python 03_task_change_layers.py --configs tutorial deeper --epochs 30
"""

import argparse
import time
from pathlib import Path

import pandas as pd

from src.data import get_data, make_loaders, make_loaders_3way
from src.engine import fit, predict, run_epoch
from src.metrics import get_loss
from src.unet import UNet
from src.utils import count_parameters, get_device, print_header, set_seed
from src.visualization import plot_bars, plot_multi_history, plot_prediction_grid

ROOT = Path(__file__).resolve().parent

CONFIGS = {
    "tutorial": dict(depth=2, base_filters=64),
    "tutorial_bn": dict(depth=2, base_filters=64, batch_norm=True),
    "shallow": dict(depth=1, base_filters=64, batch_norm=True),
    "deeper": dict(depth=3, base_filters=32, batch_norm=True),
    "deepest": dict(depth=4, base_filters=16, batch_norm=True),
    "transpose": dict(depth=3, base_filters=32, batch_norm=True, up_mode="transpose"),
}


def parse_args():
    p = argparse.ArgumentParser(description="Compare U-Net layer configurations")
    p.add_argument("--data-dir", default=None, help="Your labelled data (default: synthetic)")
    p.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(CONFIGS))
    p.add_argument("--img-size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--loss", choices=["bce", "dice", "bce_dice"], default=None,
                   help="Default: bce for synthetic data, bce_dice for your own data")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    args.loss = args.loss or ("bce_dice" if args.data_dir else "bce")
    device = get_device()
    images, masks, _, desc = get_data(args.data_dir, args.img_size, seed=args.seed)
    tag = Path(args.data_dir).name if args.data_dir else "synthetic"
    out_dir = ROOT / "outputs" / "change_layers" / tag

    print_header("Task 2: Changing the U-Net layers")
    print(f"Device: {device} | data: {desc} ({len(images)} images) | "
          f"{args.epochs} epochs, lr {args.lr}, loss {args.loss}")

    rows, histories, preds = [], {}, {}
    split = "test" if args.data_dir else "val"
    for name in args.configs:
        set_seed(args.seed)  # same initial conditions for every model
        if args.data_dir:  # own data: train / validation (best epoch) / test (reported)
            L = make_loaders_3way(images, masks, 0.1, 0.2, args.batch_size, augment=True, seed=args.seed)
            train_loader, val_loader, eval_loader = L["train_loader"], L["val_loader"], L["test_loader"]
            val_images, val_masks = L["test_images"], L["test_masks"]
        else:              # tutorial synthetic data: train / validation as in the tutorial
            train_loader, val_loader, val_images, val_masks, _ = make_loaders(
                images, masks, 0.2, args.batch_size, augment=False, seed=args.seed)
            eval_loader = val_loader
        model = UNet(**CONFIGS[name]).to(device)
        n_conv = sum(1 for m in model.modules() if m.__class__.__name__ in ("Conv2d", "ConvTranspose2d"))
        print_header(f"{name}: {CONFIGS[name]} | {count_parameters(model) / 1e6:.2f} M params, "
                     f"{n_conv} conv layers", width=70)
        loss_fn = get_loss(args.loss)
        start = time.perf_counter()
        model, hist = fit(model, train_loader, val_loader, loss_fn, device, args.epochs, args.lr,
                          verbose=False)
        train_time = time.perf_counter() - start
        res = run_epoch(model, eval_loader, loss_fn, device)
        print(f"  {'test' if args.data_dir else 'val'} IoU {res['iou']:.4f} | Dice {res['dice']:.4f} | "
              f"acc {res['accuracy']:.4f} | {train_time:.0f} s")
        rows.append({"config": name, **{k: v for k, v in CONFIGS[name].items()},
                     "conv_layers": n_conv, "params_M": round(count_parameters(model) / 1e6, 3),
                     f"{split}_iou": round(res["iou"], 4), f"{split}_dice": round(res["dice"], 4),
                     f"{split}_accuracy": round(res["accuracy"], 4), "train_time_s": round(train_time, 1)})
        histories[name] = hist
        preds[name] = predict(model, val_images, device)

    df = pd.DataFrame(rows).fillna("-")
    print_header("Comparison")
    print(df.to_string(index=False))

    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "layer_comparison.csv", index=False)
    plot_bars(list(df["config"]), {("Test IoU" if split == "test" else "Validation IoU"): list(df[f"{split}_iou"]),
                                   "Parameters (M)": list(df["params_M"]),
                                   "Training time (s)": list(df["train_time_s"])},
              out_dir / "layer_comparison.png")
    plot_multi_history(histories, out_dir / "curves.png", "U-Net variants")
    plot_prediction_grid(val_images, val_masks, preds, out_dir / "predictions_by_config.png", n=4)

    print_header("What to look for")
    print("* depth = how many times the image is down-sampled. Deeper -> larger receptive\n"
          "  field (sees bigger context), needed for large or complex objects.\n"
          "* shallow (depth 1) only sees small neighbourhoods -> blotchy masks on real images.\n"
          "* Compare tutorial vs tutorial_bn to see what BatchNorm alone changes on your data.\n"
          "  It usually stabilises training of deeper models; at depth 2 the effect is small.\n"
          "* ConvTranspose2d learns its upsampling; UpSampling2D has no weights.\n"
          "* More parameters is not automatically better on a small dataset (overfitting).")


if __name__ == "__main__":
    main()
