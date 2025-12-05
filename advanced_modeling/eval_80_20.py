"""
Eval 80/20 Split
----------------
Loads training export, runs stratified 80/20 split across classical baselines,
saves results CSV and confusion matrices PNGs under artifacts/.

Usage:
    python advanced_modeling/eval_80_20.py --train_path data/training.pkl --out_dir artifacts
"""
import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Make project root importable
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.models.io_adapters import load_training, flatten_windows
from src.models.baselines import train_all_models


def save_conf_mats(conf_mats, out_dir: str, prefix: str = "standard_80_20"):
    os.makedirs(out_dir, exist_ok=True)
    for name, cm in conf_mats.items():
        plt.figure()
        plt.imshow(cm, interpolation="nearest")
        plt.title(f"Confusion Matrix – {name} ({prefix})")
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.colorbar()
        for (i, j), val in np.ndenumerate(cm):
            plt.text(j, i, int(val), ha="center", va="center")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"cm_{prefix}_{name}.png"))
        plt.close()
        # Also save numeric confusion matrix as CSV for error analysis
        import pandas as pd
        pd.DataFrame(cm).to_csv(os.path.join(out_dir, f"cm_{prefix}_{name}.csv"), index=False)


def main(args):
    train_path = args.train_path
    out_dir = args.out_dir

    if not os.path.exists(train_path):
        print(f"❗ Missing {train_path}. Please ensure training export exists.")
        return 1

    # Load sequences and labels (groups optional)
    X_seq, y, groups = load_training(train_path)
    # Flatten for classical ML
    X = flatten_windows(X_seq)

    # Train/evaluate with stratified 80/20 inside train_all_models
    results, cms = train_all_models(X, y)

    # Save artifacts
    os.makedirs(out_dir, exist_ok=True)
    results_csv = os.path.join(out_dir, "baseline_results_80_20.csv")
    results.to_csv(results_csv, index=False)
    print(f"Saved 80/20 metrics: {results_csv}")

    save_conf_mats(cms, out_dir, prefix="standard_80_20")
    print(f"Saved confusion matrices to: {out_dir}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_path", default="data/training.pkl",
                        help="Path to training pickle/npz/joblib export")
    parser.add_argument("--out_dir", default="artifacts",
                        help="Directory to write results and images")
    raise SystemExit(main(parser.parse_args()))
