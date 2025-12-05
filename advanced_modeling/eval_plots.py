"""
Eval Plots for 80/20 Results
---------------------------
Reads artifacts/baseline_results_80_20.csv and generates bar plots
for accuracy, precision_macro, recall_macro, and f1_macro.

Usage:
    python advanced_modeling/eval_plots.py --results_csv artifacts/baseline_results_80_20.csv --out_dir artifacts/plots
"""
import os
import argparse
import pandas as pd
import matplotlib.pyplot as plt


def plot_metric_bars(df: pd.DataFrame, metric: str, out_path: str, prefix_title: str):
    # Sort by metric descending for readability
    df_sorted = df.sort_values(metric, ascending=False)
    plt.figure(figsize=(10, 6))
    plt.bar(df_sorted['model'], df_sorted[metric], color='steelblue')
    plt.ylabel(metric.replace('_', ' ').title())
    plt.xlabel('Model')
    title_metric = metric.replace('_', ' ').title()
    plt.title(f"{prefix_title} – {title_metric} by Model")
    plt.xticks(rotation=30, ha='right')
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def plot_combined_2x2(df: pd.DataFrame, out_path: str, prefix_title: str):
    metrics = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']
    titles = ['Accuracy', 'Precision (Macro)', 'Recall (Macro)', 'F1 (Macro)']
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for i, (metric, title) in enumerate(zip(metrics, titles)):
        ax = axes[i//2][i%2]
        df_sorted = df.sort_values(metric, ascending=False)
        ax.bar(df_sorted['model'], df_sorted[metric], color='steelblue')
        ax.set_title(title)
        ax.set_ylabel(title)
        ax.set_xlabel('Model')
        ax.tick_params(axis='x', rotation=30)
    fig.suptitle(f'{prefix_title} – Model Performance Overview', fontsize=16)
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.savefig(out_path)
    plt.close(fig)


def main(args):
    results_csv = args.results_csv
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_csv(results_csv)
    metrics = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']
    for m in metrics:
        out_path = os.path.join(out_dir, f"bars_{args.prefix}_{m}.png")
        plot_metric_bars(df, m, out_path, prefix_title=args.title)
        print(f"Saved {m} bars: {out_path}")

    combined_path = os.path.join(out_dir, f"combined_{args.prefix}_overview.png")
    plot_combined_2x2(df, combined_path, prefix_title=args.title)
    print(f"Saved combined figure: {combined_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results_csv', default='artifacts/baseline_results_80_20.csv')
    parser.add_argument('--out_dir', default='artifacts/plots')
    parser.add_argument('--prefix', default='80_20', help='Short identifier used in output filenames (e.g., 80_20, loso)')
    parser.add_argument('--title', default='80/20 Split', help='Title prefix used in figures')
    args = parser.parse_args()
    raise SystemExit(main(args))
