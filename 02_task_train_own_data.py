"""
Task 1 + 2: Develop Your Own Data Through Labelling, then Train and Test U-Net on It
==================================================================================

1. Label your images (see docs/LABELLING_GUIDE.md) so you have

        data/my_dataset/
            images/  photo1.jpg, photo2.jpg, ...
            masks/   photo1.png, photo2.png, ...   (white = object, black = background)

2. Train and test:
        python 02_task_train_own_data.py --data-dir data/my_dataset

   70% of the images are used for training, 10% for validation (choosing the best epoch) and 20% are
   held out for testing. The test images are never used for training or model selection.
   Reports pixel accuracy, IoU and Dice, and saves prediction pictures.

No labelled data yet? Test the pipeline with a generated dataset:
        python tools/make_shapes_dataset.py
        python 02_task_train_own_data.py --data-dir data/shapes
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from src.data import get_data, make_loaders_3way
from src.engine import fit, predict, run_epoch
from src.metrics import get_loss, iou_per_image
from src.unet import UNet
from src.utils import count_parameters, get_device, print_header, set_seed
from src.visualization import plot_history, plot_samples

ROOT = Path(__file__).resolve().parent


def parse_args():
    p = argparse.ArgumentParser(description="Train U-Net on your own labelled images")
    p.add_argument("--data-dir", default=str(ROOT / "data" / "my_dataset"))
    p.add_argument("--img-size", type=int, default=128, help="Images are resized to this (multiple of 16)")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--loss", choices=["bce", "dice", "bce_dice"], default="bce_dice")
    p.add_argument("--base-filters", type=int, default=32)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--no-batch-norm", action="store_true")
    p.add_argument("--val-ratio", type=float, default=0.1, help="validation share (chooses the best epoch)")
    p.add_argument("--test-ratio", type=float, default=0.2, help="held-out test share")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--show-names", action="store_true",
                   help="print photo file names in the figure titles (off by default, so figures are safe to publish)")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    run_name = Path(args.data_dir).name
    out_dir = ROOT / "outputs" / "own_data" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    print_header("Tasks 1-2: U-Net on your own labelled data")
    images, masks, names, desc = get_data(args.data_dir, args.img_size, seed=args.seed)
    L = make_loaders_3way(images, masks, args.val_ratio, args.test_ratio, args.batch_size, augment=True,
                          seed=args.seed)
    train_loader, val_loader, test_loader = L["train_loader"], L["val_loader"], L["test_loader"]
    val_images, val_masks, val_idx = L["test_images"], L["test_masks"], L["test_idx"]  # used for test outputs
    print(f"Device : {device}")
    print(f"Data   : {desc} | {len(images)} pairs | {L['n_train']} train / {len(val_loader.dataset)} val / "
          f"{len(test_loader.dataset)} test | object pixels {masks.mean() * 100:.1f}%")

    config = {"in_channels": 3, "out_channels": 1, "base_filters": args.base_filters,
              "depth": args.depth, "batch_norm": not args.no_batch_norm, "dropout": 0.1}
    model = UNet(**config).to(device)
    print(f"Model  : U-Net depth {args.depth}, base {args.base_filters} filters, "
          f"{count_parameters(model) / 1e6:.2f} M params | loss {args.loss} | lr {args.lr}")

    print_header("Training", width=50)
    loss_fn = get_loss(args.loss)
    model, history = fit(model, train_loader, val_loader, loss_fn, device, epochs=args.epochs,
                         lr=args.lr, checkpoint_path=out_dir / "best_model.pth",
                         checkpoint_extra={"config": config, "img_size": args.img_size,
                                           "data_dir": str(Path(args.data_dir).resolve())})

    print_header("Test results (held-out images)", width=50)
    test = run_epoch(model, test_loader, loss_fn, device)
    for k in ["loss", "accuracy", "iou", "dice", "precision", "recall"]:
        print(f"  {k:<10s}: {test[k]:.4f}")

    probs = predict(model, val_images, device)
    scores = iou_per_image(probs, val_masks)
    test_names = [names[i] for i in val_idx]
    pd.DataFrame({"image": test_names, "iou": scores.numpy().round(4)}).to_csv(
        out_dir / "per_image_iou.csv", index=False)
    order = torch.argsort(scores, descending=True)
    plot_samples(val_images[order], val_masks[order], probs[order], out_dir / "test_predictions.png",
                 n=min(6, len(order)), scores=scores[order].tolist(),
                 titles=[test_names[i] for i in order] if args.show_names else None)
    worst = order.flip(0)
    plot_samples(val_images[worst], val_masks[worst], probs[worst], out_dir / "worst_predictions.png",
                 n=min(3, len(worst)), scores=scores[worst].tolist(),
                 titles=[test_names[i] for i in worst] if args.show_names else None)
    plot_history(history, out_dir / "training_curves.png", f"U-Net on {run_name}")
    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    (out_dir / "results.json").write_text(json.dumps(
        {**vars(args), "best_epoch_on_validation": int(history["val_iou"].index(max(history["val_iou"])) + 1),
         **{f"test_{k}": round(v, 4) for k, v in test.items()}}, indent=2))
    print(f"\nResults saved in {out_dir}")
    print(f"Predict a new image: python 05_predict.py --checkpoint \"{out_dir / 'best_model.pth'}\" "
          f"--image path/to/photo.jpg")


if __name__ == "__main__":
    main()
