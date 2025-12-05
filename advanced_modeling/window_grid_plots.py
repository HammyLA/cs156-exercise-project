"""
Plots for Window Size Grid (80/20)
----------------------------------
Reads artifacts/window_grid_80_20.csv and generates comparison plots:
- Grouped bar charts per metric (models on x-axis, bars colored by window size)
- Combined overview figure for F1-macro

Usage:
    python advanced_modeling/window_grid_plots.py --grid_csv artifacts/window_grid_80_20.csv --out_dir artifacts/plots
"""
import os
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


def grouped_bars(df: pd.DataFrame, metric: str, out_path: str):
    models = df['model'].unique()
    window_sizes = sorted(df['window_size'].unique())
    # Prepare data matrix (models x window_sizes)
    data = np.zeros((len(models), len(window_sizes)))
    for i, m in enumerate(models):
        for j, w in enumerate(window_sizes):
            val = df[(df['model'] == m) & (df['window_size'] == w)][metric].values
            data[i, j] = val[0] if len(val) else np.nan
    # Plot grouped bars
    x = np.arange(len(models))
    width = 0.8 / len(window_sizes)
    plt.figure(figsize=(14, 7))
    for j, w in enumerate(window_sizes):
        plt.bar(x + j*width, data[:, j], width, label=f"w={w}")
    plt.xticks(x + width*(len(window_sizes)-1)/2, models, rotation=30, ha='right')
    plt.ylabel(metric.replace('_',' ').title())
    plt.xlabel('Model')
    plt.title(f"80/20 – {metric.replace('_',' ').title()} across Window Sizes")
    plt.legend(ncol=2)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def f1_overview(df: pd.DataFrame, out_path: str):
    # Line plot per model over window sizes for F1
    window_sizes = sorted(df['window_size'].unique())
    models = df['model'].unique()
    plt.figure(figsize=(14, 7))
    for m in models:
        vals = [df[(df['model']==m) & (df['window_size']==w)]['f1_macro'].values[0] for w in window_sizes]
        plt.plot(window_sizes, vals, marker='o', label=m)
    plt.xlabel('Window Size')
    plt.ylabel('F1 (Macro)')
    plt.title('80/20 – F1 (Macro) vs Window Size (per Model)')
    plt.legend(ncol=2)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def main(args):
    df = pd.read_csv(args.grid_csv)
    os.makedirs(args.out_dir, exist_ok=True)
    for m in ['accuracy','precision_macro','recall_macro','f1_macro']:
        out_path = os.path.join(args.out_dir, f"bars_grid_80_20_{m}.png")
        grouped_bars(df, m, out_path)
        print(f"Saved grouped bars: {out_path}")
    overview_path = os.path.join(args.out_dir, "overview_grid_80_20_f1.png")
    f1_overview(df, overview_path)
    print(f"Saved F1 overview: {overview_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--grid_csv', default='artifacts/window_grid_80_20.csv')
    parser.add_argument('--out_dir', default='artifacts/plots')
    args = parser.parse_args()
    raise SystemExit(main(args))
