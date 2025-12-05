"""
Error Analysis via Stratified K-Fold CV (no 80/20 or LOSO)
---------------------------------------------------------
Runs stratified K-fold CV across classical baselines and performs error analysis:
- Aggregated confusion matrices per model
- Per-class precision/recall/F1
- Most-confused class pairs (off-diagonal totals)
- Saves CSVs and a markdown summary

Usage:
    python advanced_modeling/error_analysis_cv.py --train_path data/training.pkl --out_dir artifacts --k 5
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
from src.models.baselines import default_models
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)


def aggregate_confusion(cm_list):
    agg = None
    for cm in cm_list:
        if agg is None:
            agg = cm.copy()
        else:
            agg = agg + cm
    return agg


def plot_confusion(cm: np.ndarray, classes: np.ndarray, title: str, out_path: str):
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.colorbar()
    # annotations
    for (i, j), val in np.ndenumerate(cm):
        plt.text(j, i, int(val), ha="center", va="center")
    plt.xticks(np.arange(len(classes)), classes)
    plt.yticks(np.arange(len(classes)), classes)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def top_confusions(cm: np.ndarray, classes: np.ndarray, top_k: int = 5):
    pairs = []
    for i in range(len(classes)):
        for j in range(len(classes)):
            if i == j:
                continue
            pairs.append(((classes[i], classes[j]), cm[i, j]))
    pairs.sort(key=lambda x: x[1], reverse=True)
    return pairs[:top_k]


def main(args):
    train_path = args.train_path
    out_dir = args.out_dir
    k = args.k

    os.makedirs(out_dir, exist_ok=True)

    X_seq, y, _groups = load_training(train_path)
    X = flatten_windows(X_seq)
    classes = np.unique(y)

    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    models = default_models()

    # accumulators
    metric_sums = {m: {"accuracy": 0.0, "precision_macro": 0.0, "recall_macro": 0.0, "f1_macro": 0.0} for m in models}
    per_class_sums = {m: {"precision": np.zeros(len(classes)), "recall": np.zeros(len(classes)), "f1": np.zeros(len(classes))} for m in models}
    cms_accum = {m: [] for m in models}

    for tr_idx, te_idx in skf.split(X, y):
        X_tr, X_te = X[tr_idx], X[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]
        for name, clf in models.items():
            clf.fit(X_tr, y_tr)
            y_hat = clf.predict(X_te)

            acc = accuracy_score(y_te, y_hat)
            prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(y_te, y_hat, average="macro", zero_division=0)
            prec_c, rec_c, f1_c, _ = precision_recall_fscore_support(y_te, y_hat, average=None, labels=classes, zero_division=0)
            cm = confusion_matrix(y_te, y_hat, labels=classes)

            metric_sums[name]["accuracy"] += acc
            metric_sums[name]["precision_macro"] += prec_m
            metric_sums[name]["recall_macro"] += rec_m
            metric_sums[name]["f1_macro"] += f1_m

            per_class_sums[name]["precision"] += prec_c
            per_class_sums[name]["recall"] += rec_c
            per_class_sums[name]["f1"] += f1_c

            cms_accum[name].append(cm)

    # Aggregate and save
    rows = []
    for name in models.keys():
        rows.append({
            "model": name,
            "accuracy": metric_sums[name]["accuracy"] / k,
            "precision_macro": metric_sums[name]["precision_macro"] / k,
            "recall_macro": metric_sums[name]["recall_macro"] / k,
            "f1_macro": metric_sums[name]["f1_macro"] / k,
        })
    summary_df = pd.DataFrame(rows).sort_values("f1_macro", ascending=False).reset_index(drop=True)
    summary_csv = os.path.join(out_dir, "error_summary_cv.csv")
    summary_df.to_csv(summary_csv, index=False)
    print(f"Saved CV summary: {summary_csv}")

    # Per-class metrics
    class_rows = []
    for name in models.keys():
        class_rows.append(pd.DataFrame({
            "class": classes,
            "precision": per_class_sums[name]["precision"] / k,
            "recall": per_class_sums[name]["recall"] / k,
            "f1": per_class_sums[name]["f1"] / k,
            "model": name,
        }))
    class_df = pd.concat(class_rows, axis=0)
    class_csv = os.path.join(out_dir, "per_class_metrics_cv.csv")
    class_df.to_csv(class_csv, index=False)
    print(f"Saved per-class metrics: {class_csv}")

    # Confusion matrices and top confusions
    report_lines = ["# Error Analysis (Stratified CV)", ""]
    for name in models.keys():
        agg_cm = aggregate_confusion(cms_accum[name])
        cm_png = os.path.join(out_dir, f"cm_cv_{name}.png")
        plot_confusion(agg_cm, classes, f"CV Confusion – {name}", cm_png)
        pd.DataFrame(agg_cm).to_csv(os.path.join(out_dir, f"cm_cv_{name}.csv"), index=False)
        # top confusions
        top = top_confusions(agg_cm, classes, top_k=5)
        report_lines.append(f"## {name}")
        report_lines.append("Top confused pairs (true → predicted, count):")
        for (t,p), c in top:
            report_lines.append(f"- {t} → {p}: {int(c)}")
        report_lines.append("")

    md_path = os.path.join(out_dir, "error_analysis_cv.md")
    with open(md_path, "w") as f:
        f.write("\n".join(report_lines))
    print(f"Saved markdown report: {md_path}")

    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_path", default="data/training.pkl")
    parser.add_argument("--out_dir", default="artifacts")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    raise SystemExit(main(args))
