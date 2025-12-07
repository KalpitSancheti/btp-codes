#!/usr/bin/env python3
"""
SAC Training Analysis and Plotting Script

Comprehensive analysis and plotting for SAC tunnel navigation training logs.

Usage:
    python graph.py --latest                    # Use latest training directory
    python graph.py --csv path/to/file.csv      # Use specific CSV file
    python graph.py --dir training_directory    # Use specific training directory

Features:
    - Training progress plots (rewards, episode length, forward progress)
    - Success rate analysis
    - Collision analysis
    - Detailed performance metrics
    - Comprehensive training summary
"""

import argparse
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import glob
from datetime import datetime

# Set style for better-looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def load_training_data(csv_path):
    # Robust loader similar to previous script -- accepts headerless CSVs
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        first_line = f.readline().strip()
    first_items = [it.strip().lower() for it in first_line.split(',')]
    header_present = any(col in first_items for col in EXPECTED_COLS)

    if header_present:
        df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[''])
    else:
        df0 = pd.read_csv(path, header=None, dtype=str, keep_default_na=False, na_values=[''])
        ncols = df0.shape[1]
        colnames = []
        for i in range(ncols):
            if i < len(EXPECTED_COLS):
                colnames.append(EXPECTED_COLS[i])
            else:
                colnames.append(f"extra_col_{i - len(EXPECTED_COLS) + 1}")
        df0.columns = colnames
        df = df0

    # coerce numeric columns where possible
    for col in ['episode','total_steps','episode_reward','episode_length','max_y_distance','override_count','min_clear_above','wall_time']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Parse checkpoints field if present
    if 'checkpoints_reached' in df.columns:
        def parse(cell):
            if pd.isna(cell) or str(cell).strip() == "":
                return []
            s = str(cell)
            parts = s.split('|') if '|' in s else s.split(',')
            out = []
            for p in parts:
                p = p.strip()
                if p == "":
                    continue
                try:
                    v = float(p)
                    if abs(v - round(v)) < 1e-9:
                        out.append(int(round(v)))
                    else:
                        out.append(v)
                except Exception:
                    out.append(p)
            return out
        df['checkpoints_parsed'] = df['checkpoints_reached'].apply(parse)
        df['n_checkpoints'] = df['checkpoints_parsed'].apply(lambda x: len(x) if isinstance(x, list) else 0)
    else:
        df['checkpoints_parsed'] = [[] for _ in range(len(df))]
        df['n_checkpoints'] = 0

    if 'episode' not in df.columns or df['episode'].isnull().all():
        df['episode'] = np.arange(1, len(df) + 1)

    df = df.sort_values(by='episode').reset_index(drop=True)
    return df

def robust_roll(series, window, method="median"):
    if window <= 1 or len(series) < 3:
        return series
    if method == "median":
        return series.rolling(window=window, center=True, min_periods=1).median()
    else:
        return series.rolling(window=window, center=True, min_periods=1).mean()

def plot_combined(df, outdir, window=None, clip_pct=95, show=False):
    os.makedirs(outdir, exist_ok=True)
    n = len(df)
    # sensible defaults
    if window is None:
        window = max(5, int(max(5, n/30)))
    # clip percentiles
    lowp = (100.0 - clip_pct) / 2.0
    highp = 100.0 - lowp

    ep = df['episode'].values

    # ---------- Episode reward ----------
    reward = df['episode_reward'].fillna(np.nan)
    r_low, r_high = np.nanpercentile(reward.dropna(), [lowp, highp]) if reward.dropna().size>0 else (np.nan, np.nan)
    r_clip = reward.clip(lower=r_low, upper=r_high) if not np.isnan(r_low) else reward

    r_smooth = robust_roll(r_clip, window, method="median")

    # ---------- Episode length ----------
    length = df['episode_length'].fillna(np.nan)
    l_low, l_high = np.nanpercentile(length.dropna(), [lowp, highp]) if length.dropna().size>0 else (np.nan, np.nan)
    l_clip = length.clip(lower=l_low, upper=l_high) if not np.isnan(l_low) else length
    l_smooth = robust_roll(l_clip, window, method="median")

    # ---------- Max Y ----------
    maxy = df['max_y_distance'].fillna(np.nan)
    y_low, y_high = np.nanpercentile(maxy.dropna(), [lowp, highp]) if maxy.dropna().size>0 else (np.nan, np.nan)
    y_clip = maxy.clip(lower=y_low, upper=y_high) if not np.isnan(y_low) else maxy
    y_smooth = robust_roll(y_clip, window, method="median")

    # Subsample factor to avoid overplotting for scatter (approx 4000 points max)
    subsample_every = max(1, int(len(df) / 1000))
    subsample_idx = np.arange(0, len(df), subsample_every)

    # Figure layout: 3 rows
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True,
                             gridspec_kw={'height_ratios':[1,1,0.6]})
    ax_r, ax_lm, ax_term = axes

    # Reward plot
    ax_r.scatter(ep[subsample_idx], reward.values[subsample_idx], s=8, alpha=0.25, label='raw reward (subsampled)')
    ax_r.plot(ep, r_smooth, color='tab:orange', linewidth=2.0, label=f'rolling median (w={window})')
    # highlight outliers beyond clip as faint red markers
    if not np.isnan(r_low):
        outlier_mask = (reward < r_low) | (reward > r_high)
        ax_r.scatter(ep[outlier_mask], reward.values[outlier_mask], s=18, alpha=0.5, color='tab:red', marker='x', label='outliers')
    ax_r.set_ylabel('Episode reward')
    ax_r.legend(loc='upper left')
    ax_r.grid(True, alpha=0.4)

    # Episode length and MaxY plot (twin axis)
    ax_l = ax_lm
    ax_l.plot(ep, l_smooth, color='tab:blue', linewidth=1.5, label=f'length (median w={window})')
    ax_l.scatter(ep[subsample_idx], length.values[subsample_idx], s=8, alpha=0.2, color='tab:blue')
    ax_l.set_ylabel('Episode length', color='tab:blue')
    ax_l.tick_params(axis='y', labelcolor='tab:blue')
    ax_l.grid(True, alpha=0.25)

    ax_rh = ax_l.twinx()
    ax_rh.plot(ep, y_smooth, color='tab:green', linewidth=1.6, label=f'max Y (median w={window})')
    ax_rh.scatter(ep[subsample_idx], maxy.values[subsample_idx], s=8, alpha=0.2, color='tab:green')
    if not np.isnan(y_low):
        outlier_mask_y = (maxy < y_low) | (maxy > y_high)
        ax_rh.scatter(ep[outlier_mask_y], maxy.values[outlier_mask_y], s=18, alpha=0.5, color='tab:red', marker='x')
    ax_rh.set_ylabel('Max Y distance', color='tab:green')
    ax_rh.tick_params(axis='y', labelcolor='tab:green')

    # Compact legends
    lines_l, labels_l = ax_l.get_legend_handles_labels()
    lines_rh, labels_rh = ax_rh.get_legend_handles_labels()
    ax_l.legend(lines_l + lines_rh, labels_l + labels_rh, loc='upper left')

    # Termination histogram
    if 'termination_reason' in df.columns:
        counts = df['termination_reason'].fillna('unknown').value_counts()
        ax_term.bar(counts.index.astype(str), counts.values, color='tab:gray', alpha=0.9)
        ax_term.set_ylabel('Termination count')
        ax_term.set_xlabel('Episode')
        ax_term.set_xticks([])  # avoid overcrowding
        # annotate counts
        for i,(k,v) in enumerate(counts.items()):
            ax_term.text(i, v + max(1, int(0.02*len(df))), str(v), ha='center', va='bottom', fontsize=9)
        ax_term.set_title('Termination reasons (counts)')
    else:
        ax_term.text(0.5, 0.5, 'No termination_reason column found', transform=ax_term.transAxes, ha='center', va='center')
        ax_term.set_xticks([])

    fig.suptitle('Training summary', fontsize=14)
    plt.xlabel('Episode')
    plt.tight_layout(rect=[0, 0.03, 1, 0.96])

    combined_path = os.path.join(outdir, 'training_summary_combined.png')
    fig.savefig(combined_path, dpi=200)
    print(f"Saved combined summary: {combined_path}")

    # Also save separate clean plots: reward, length, maxy
    # Reward only
    fig1, ax1 = plt.subplots(figsize=(12,4))
    ax1.plot(ep, r_smooth, color='tab:orange', linewidth=2)
    ax1.scatter(ep[subsample_idx], reward.values[subsample_idx], s=8, alpha=0.25)
    ax1.set_ylabel('Episode reward')
    ax1.set_xlabel('Episode')
    ax1.grid(True, alpha=0.4)
    fig1.tight_layout()
    p1 = os.path.join(outdir, 'episode_reward_smoothed.png')
    fig1.savefig(p1, dpi=180)
    plt.close(fig1)
    print(f"Saved {p1}")

    # Length + MaxY cleaned (smoothed)
    fig2, ax2 = plt.subplots(figsize=(12,4))
    ax2.plot(ep, l_smooth, color='tab:blue', label='episode length (median)')
    ax2.set_ylabel('Episode length', color='tab:blue')
    ax2.set_xlabel('Episode')
    ax2.grid(True, alpha=0.3)
    ax2_t = ax2.twinx()
    ax2_t.plot(ep, y_smooth, color='tab:green', label='max Y (median)')
    ax2_t.set_ylabel('Max Y distance', color='tab:green')
    # legends
    lines2, labels2 = ax2.get_legend_handles_labels()
    lines3, labels3 = ax2_t.get_legend_handles_labels()
    ax2.legend(lines2 + lines3, labels2 + labels3, loc='upper left')
    fig2.tight_layout()
    p2 = os.path.join(outdir, 'length_maxy_smoothed.png')
    fig2.savefig(p2, dpi=180)
    plt.close(fig2)
    print(f"Saved {p2}")

    # checkpoints progression (if present)
    if 'n_checkpoints' in df.columns:
        fig3, ax3 = plt.subplots(figsize=(12,3))
        ax3.plot(ep, df['n_checkpoints'].values, alpha=0.6, label='checkpoints per episode')
        ax3.plot(ep, df['n_checkpoints'].cumsum().values, alpha=0.9, label='cumulative checkpoints')
        ax3.set_xlabel('Episode')
        ax3.set_ylabel('Count')
        ax3.legend()
        fig3.tight_layout()
        p3 = os.path.join(outdir, 'checkpoints_progress.png')
        fig3.savefig(p3, dpi=180)
        plt.close(fig3)
        print(f"Saved {p3}")

    if show:
        plt.show()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default="sac_training_logs/training_log.csv", help="Path to training CSV")
    parser.add_argument("--outdir", type=str, default="sac_training_logs/plots", help="Output directory")
    parser.add_argument("--window", type=int, default=None, help="Rolling window size for smoothing")
    parser.add_argument("--clip", type=float, default=95.0, help="Percentile clip for smoothing (0-100). Lower reduces influence of outliers.")
    parser.add_argument("--show", action='store_true', help="Show plots interactively")
    args = parser.parse_args()

    df = load_csv_flexible(args.csv)
    print(f"Loaded {len(df)} rows from {args.csv}")
    plot_combined(df, args.outdir, window=args.window, clip_pct=float(args.clip), show=args.show)

if __name__ == "__main__":
    main()
