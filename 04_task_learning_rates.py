"""
Task 3: Use Different Learning Rates and Visualise the Results
==============================================================

Trains the same U-Net (same initial weights, same data order) with several
learning rates and compares loss curves, validation IoU and predicted masks.

Usage:
    python 04_task_learning_rates.py                                  # synthetic data
    python 04_task_learning_rates.py --data-dir data/my_dataset       # your own data
    python 04_task_learning_rates.py --lrs 0.1 0.01 0.001 0.0001 0.00001 --epochs 20
"""

import argparse
import copy
from pathlib import Path

import pandas as pd

from src.data import get_data, make_loaders, make_loaders_3way
from src.engine import fit, predict, run_epoch
from src.metrics import get_loss
from src.unet import UNet
from src.utils import get_device, print_header, set_seed
from src.visualization import plot_bars, plot_multi_history, plot_prediction_grid

ROOT = Path(__file__).resolve().parent


def parse_args():
    p = argparse.ArgumentParser(description="Compare learning rates for U-Net")
    p.add_argument("--data-dir", default=None, help="Your labelled data (default: synthetic)")
    p.add_argument("--lrs", type=float, nargs="+", default=[1e-2, 1e-3, 1e-4, 1e-5])
    p.add_argument("--img-size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--base-filters", type=int, default=32)
    p.add_argument("--no-batch-norm", action="store_true")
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
    out_dir = ROOT / "outputs" / "learning_rates" / tag

    print_header("Task 3: Different learning rates")
    print(f"Device: {device} | data: {desc} ({len(images)} images) | "
          f"U-Net depth {args.depth}, {args.base_filters} filters | {args.epochs} epochs | loss {args.loss}")

    set_seed(args.seed)
    initial_model = UNet(depth=args.depth, base_filters=args.base_filters, batch_norm=not args.no_batch_norm)
    initial_state = copy.deepcopy(initial_model.state_dict())  # identical start for every LR

    rows, histories, preds = [], {}, {}
    for lr in args.lrs:
        set_seed(args.seed)
        if args.data_dir:  # own data: train / validation (best epoch) / test (reported)
            L = make_loaders_3way(images, masks, 0.1, 0.2, args.batch_size, augment=True, seed=args.seed)
            train_loader, val_loader, eval_loader = L["train_loader"], L["val_loader"], L["test_loader"]
            val_images, val_masks = L["test_images"], L["test_masks"]
        else:
            train_loader, val_loader, val_images, val_masks, _ = make_loaders(
                images, masks, 0.2, args.batch_size, augment=False, seed=args.seed)
            eval_loader = val_loader
        model = UNet(depth=args.depth, base_filters=args.base_filters, batch_norm=not args.no_batch_norm)
        model.load_state_dict(initial_state)
        model.to(device)
        label = f"lr={lr:g}"
        print(f"\nTraining with {label} ...")
        loss_fn = get_loss(args.loss)
        model, hist = fit(model, train_loader, val_loader, loss_fn, device, args.epochs, lr,
                          verbose=False)
        res = run_epoch(model, eval_loader, loss_fn, device)
        best_epoch = hist["val_iou"].index(max(hist["val_iou"])) + 1
        split = "test" if args.data_dir else "val"
        print(f"  final train loss {hist['train_loss'][-1]:.4f} | {split} IoU {res['iou']:.4f} "
              f"(best epoch {best_epoch} on validation) | Dice {res['dice']:.4f}")
        rows.append({"learning_rate": lr, "final_train_loss": round(hist["train_loss"][-1], 5),
                     "final_val_loss": round(hist["val_loss"][-1], 5),
                     f"{split}_iou": round(res["iou"], 4), f"{split}_dice": round(res["dice"], 4),
                     "best_val_iou": round(max(hist["val_iou"]), 4), "best_epoch": best_epoch})
        histories[label] = hist
        preds[label] = predict(model, val_images, device)

    df = pd.DataFrame(rows)
    print_header("Comparison")
    print(df.to_string(index=False))

    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "learning_rate_comparison.csv", index=False)
    plot_multi_history(histories, out_dir / "lr_curves.png", "Effect of the learning rate")
    plot_prediction_grid(val_images, val_masks, preds, out_dir / "predictions_by_lr.png", n=4)
    iou_col = "test_iou" if args.data_dir else "val_iou"
    plot_bars([f"{lr:g}" for lr in args.lrs], {("Test IoU" if args.data_dir else "Validation IoU"): list(df[iou_col]),
                                               "Final training loss": list(df["final_train_loss"])},
              out_dir / "lr_comparison.png")

    print_header("What to look for")
    print("* Too high (e.g. 1e-2 or more): loss jumps around or gets stuck, the model may predict\n"
          "  an all-black / all-white mask (training is unstable).\n"
          "* Good (around 1e-3 ... 1e-4 with Adam): loss falls quickly and smoothly, high IoU.\n"
          "* Too low (1e-5): stable but very slow - after the same number of epochs the\n"
          "  masks are still blurry / incomplete (under-trained).")


if __name__ == "__main__":
    main()
