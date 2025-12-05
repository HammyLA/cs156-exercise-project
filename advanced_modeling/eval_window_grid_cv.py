"""
Evaluate Multiple Window Sizes via Stratified K-Fold CV
------------------------------------------------------
Resample sequences to target window sizes and evaluate classical baselines
using stratified K-fold cross-validation (no fixed holdout, no LOSO).

Saves combined CSV with mean metrics across folds.

Usage:
    python advanced_modeling/eval_window_grid_cv.py --train_path data/training.pkl \
        --out_dir artifacts --window_sizes 25 35 45 50 60 70 80 90 100 120 --k 5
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
from src.models.baselines import default_models
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def resample_sequences(X_seq: np.ndarray, target_len: int) -> np.ndarray:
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


def cv_eval(X: np.ndarray, y: np.ndarray, k: int = 5):
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    models = default_models()
    metrics_accum = {m: {'accuracy': 0.0, 'precision_macro': 0.0, 'recall_macro': 0.0, 'f1_macro': 0.0} for m in models}
    for tr_idx, te_idx in skf.split(X, y):
        X_tr, X_te = X[tr_idx], X[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]
        for name, clf in models.items():
            clf.fit(X_tr, y_tr)
            y_hat = clf.predict(X_te)
            acc = accuracy_score(y_te, y_hat)
            prec, rec, f1, _ = precision_recall_fscore_support(y_te, y_hat, average='macro', zero_division=0)
            metrics_accum[name]['accuracy'] += acc
            metrics_accum[name]['precision_macro'] += prec
            metrics_accum[name]['recall_macro'] += rec
            metrics_accum[name]['f1_macro'] += f1
    rows = []
    for name in models.keys():
        rows.append({
            'model': name,
            'accuracy': metrics_accum[name]['accuracy'] / k,
            'precision_macro': metrics_accum[name]['precision_macro'] / k,
            'recall_macro': metrics_accum[name]['recall_macro'] / k,
            'f1_macro': metrics_accum[name]['f1_macro'] / k,
        })
    return pd.DataFrame(rows).sort_values('f1_macro', ascending=False).reset_index(drop=True)


def main(args):
    X_seq, y, _groups = load_training(args.train_path)
    os.makedirs(args.out_dir, exist_ok=True)
    all_rows = []
    for w in args.window_sizes:
        Xw = resample_sequences(X_seq, w)
        Xf = flatten_windows(Xw)
        df = cv_eval(Xf, y, k=args.k)
        df['window_size'] = w
        all_rows.append(df)
        print(f"✓ CV evaluated window_size={w}")
    combined = pd.concat(all_rows, axis=0).reset_index(drop=True)
    out_csv = os.path.join(args.out_dir, 'window_grid_cv.csv')
    combined.to_csv(out_csv, index=False)
    print(f"Saved CV grid metrics: {out_csv}")
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_path', default='data/training.pkl')
    parser.add_argument('--out_dir', default='artifacts')
    parser.add_argument('--window_sizes', nargs='+', type=int, default=[25,35,45,50,60,70,80,90,100,120])
    parser.add_argument('--k', type=int, default=5)
    args = parser.parse_args()
    raise SystemExit(main(args))
