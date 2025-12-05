"""
LOSO Evaluation
---------------
Leave-One-Subject-Out evaluation using groups from training export.
Trains classical baselines on N-1 subjects, tests on the held-out subject,
then aggregates metrics across folds and saves confusion matrices.

Usage:
    python advanced_modeling/eval_loso.py --train_path data/training.pkl --out_dir artifacts
"""
import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict

# Make project root importable
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.models.io_adapters import load_training, flatten_windows
from src.models.baselines import default_models
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)


def eval_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred)
    return acc, prec, rec, f1, cm


def save_conf_mats(conf_mats, out_dir: str, prefix: str = "loso"):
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

    # Load sequences, labels, and groups
    X_seq, y, groups = load_training(train_path)
    if groups is None:
        print("❗ No groups found in training export (needed for LOSO).")
        print("   Ensure notebook export includes 'groups' or 'subject_windows'.")
        return 1

    # Flatten for classical ML
    X = flatten_windows(X_seq)

    subjects = np.unique(groups)
    models = default_models()

    # Accumulate per-model metrics across folds
    metric_sums = {m: {"accuracy": 0.0, "precision_macro": 0.0, "recall_macro": 0.0, "f1_macro": 0.0} for m in models}
    conf_sums = {m: None for m in models}
    fold_counts = {m: 0 for m in models}

    for subj in subjects:
        tr_idx = groups != subj
        te_idx = groups == subj
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_te, y_te = X[te_idx], y[te_idx]

        for name, clf in models.items():
            clf.fit(X_tr, y_tr)
            y_hat = clf.predict(X_te)
            acc, prec, rec, f1, cm = eval_metrics(y_te, y_hat)

            metric_sums[name]["accuracy"] += acc
            metric_sums[name]["precision_macro"] += prec
            metric_sums[name]["recall_macro"] += rec
            metric_sums[name]["f1_macro"] += f1
            fold_counts[name] += 1

            if conf_sums[name] is None:
                conf_sums[name] = cm
            else:
                conf_sums[name] = conf_sums[name] + cm

    # Average metrics over folds
    rows = []
    for name in models.keys():
        k = fold_counts[name]
        rows.append({
            "model": name,
            "accuracy": metric_sums[name]["accuracy"] / k if k else 0.0,
            "precision_macro": metric_sums[name]["precision_macro"] / k if k else 0.0,
            "recall_macro": metric_sums[name]["recall_macro"] / k if k else 0.0,
            "f1_macro": metric_sums[name]["f1_macro"] / k if k else 0.0,
        })

    results = (
        pd.DataFrame(rows)
        .sort_values("f1_macro", ascending=False)
        .reset_index(drop=True)
    )

    # Save artifacts
    os.makedirs(out_dir, exist_ok=True)
    results_csv = os.path.join(out_dir, "baseline_results_loso.csv")
    results.to_csv(results_csv, index=False)
    print(f"Saved LOSO metrics: {results_csv}")

    save_conf_mats(conf_sums, out_dir, prefix="loso")
    print(f"Saved LOSO confusion matrices to: {out_dir}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_path", default="data/training.pkl",
                        help="Path to training pickle/npz/joblib export")
    parser.add_argument("--out_dir", default="artifacts",
                        help="Directory to write results and images")
    raise SystemExit(main(parser.parse_args()))
