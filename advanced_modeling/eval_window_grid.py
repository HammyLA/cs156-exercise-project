"""
Evaluate Multiple Window Sizes (80/20)
-------------------------------------
Resample the existing sequences to a set of target window sizes, then run the
classical baselines with a stratified 80/20 split and collect metrics.

Saves a combined CSV with results across window sizes.

Usage:
    python advanced_modeling/eval_window_grid.py --train_path data/training.pkl \
        --out_dir artifacts --window_sizes 25 35 45 50 60 70 80 90 100 120
"""
import os
import sys
import argparse
import numpy as np
import pandas as pd

# Make project root importable
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.models.io_adapters import load_training
from src.models.baselines import train_all_models


def resample_sequences(X_seq: np.ndarray, target_len: int) -> np.ndarray:
    """Resample each sequence along time axis to target_len using linear interpolation."""
    N, T, F = X_seq.shape
    if T == target_len:
        return X_seq.copy()
    xp = np.linspace(0, 1, T)
    x_new = np.linspace(0, 1, target_len)
    X_out = np.empty((N, target_len, F), dtype=X_seq.dtype)
    for n in range(N):
        for f in range(F):
            X_out[n, :, f] = np.interp(x_new, xp, X_seq[n, :, f])
    return X_out


def flatten_windows(X_seq: np.ndarray) -> np.ndarray:
    return X_seq.reshape(X_seq.shape[0], -1)


def main(args):
    train_path = args.train_path
    out_dir = args.out_dir
    window_sizes = args.window_sizes

    if not os.path.exists(train_path):
        print(f"❗ Missing {train_path}.")
        return 1

    X_seq, y, _groups = load_training(train_path)

    all_rows = []
    for w in window_sizes:
        Xw = resample_sequences(X_seq, w)
        X_flat = flatten_windows(Xw)
        results, _cms = train_all_models(X_flat, y)
        results['window_size'] = w
        all_rows.append(results)
        print(f"✓ Evaluated window_size={w}")

    combined = pd.concat(all_rows, axis=0).reset_index(drop=True)
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, "window_grid_80_20.csv")
    combined.to_csv(out_csv, index=False)
    print(f"Saved grid metrics: {out_csv}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_path", default="data/training.pkl")
    parser.add_argument("--out_dir", default="artifacts")
    parser.add_argument("--window_sizes", nargs='+', type=int,
                        default=[25,35,45,50,60,70,80,90,100,120])
    args = parser.parse_args()
    raise SystemExit(main(args))
