"""Copy the own-data results from outputs/ (git-ignored) into results/own_data/ (shown on GitHub) and pack them
into own_data_results.zip, ready to send.

Only figures and summary tables are copied - no photo names, no per-image lists and no model weights.

    python tools/collect_own_results.py --name my_dataset
"""
import argparse
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FILES = {
    "own_data/{n}/training_curves.png": "02_training_curves.png",
    "own_data/{n}/test_predictions.png": "02_test_predictions.png",
    "own_data/{n}/worst_predictions.png": "02_worst_predictions.png",
    "own_data/{n}/results.json": "02_results.json",
    "own_data/{n}/history.csv": "02_history.csv",
    "change_layers/{n}/layer_comparison.csv": "03_layer_comparison.csv",
    "change_layers/{n}/layer_comparison.png": "03_layer_comparison.png",
    "change_layers/{n}/curves.png": "03_curves.png",
    "change_layers/{n}/predictions_by_config.png": "03_predictions_by_config.png",
    "learning_rates/{n}/learning_rate_comparison.csv": "04_learning_rate_comparison.csv",
    "learning_rates/{n}/lr_curves.png": "04_lr_curves.png",
    "learning_rates/{n}/lr_comparison.png": "04_lr_comparison.png",
    "learning_rates/{n}/predictions_by_lr.png": "04_predictions_by_lr.png",
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="my_dataset", help="name of the data folder inside data/")
    a = p.parse_args()
    dst = ROOT / "results" / "own_data"
    dst.mkdir(parents=True, exist_ok=True)
    found, missing = [], []
    for src, out in FILES.items():
        f = ROOT / "outputs" / src.format(n=a.name)
        if f.exists():
            shutil.copy(f, dst / out); found.append(out)
        else:
            missing.append(str(f.relative_to(ROOT)))
    zpath = ROOT / "own_data_results.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for out in found:
            z.write(dst / out, f"own_data/{out}")
    print(f"copied {len(found)} files to {dst.relative_to(ROOT)}")
    if missing:
        print("missing (did a step fail?):", *missing, sep="\n  ")
    print(f"\nSend this file: {zpath}")


if __name__ == "__main__":
    main()
