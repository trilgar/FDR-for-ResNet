#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ISIC2024 Phase 0A: FD distribution analysis.

Loads pre-computed FD CSV and analyzes:
- Per-class FD statistics (mean, std, median)
- Cohen's d effect size
- Kolmogorov-Smirnov test for distribution difference
- Histogram overlap
- Train/test split sanity (random_state=62 should not introduce shift)
- Plots histograms per class
"""

import os, sys, datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp
from sklearn.model_selection import train_test_split

DATA_PATH = "F:/datasets/ISIC2024"
IMG_DIR = os.path.join(DATA_PATH, "train-image", "image")
CSV_PATH = os.path.join(DATA_PATH, "train-metadata-balanced_with_fd.csv")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ISIC_ROOT = os.path.join(PROJECT_ROOT, "isic2024_fdr")
METRICS_DIR = os.path.join(ISIC_ROOT, "saved_metrics")
PLOTS_DIR = os.path.join(ISIC_ROOT, "plots")
os.makedirs(METRICS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

OUT_TXT = os.path.join(METRICS_DIR, "phase0a_fd_analysis.txt")
HIST_PLOT = os.path.join(PLOTS_DIR, "phase0a_fd_histogram.png")


def histogram_overlap(a, b, bins=50):
    lo = min(a.min(), b.min())
    hi = max(a.max(), b.max())
    edges = np.linspace(lo, hi, bins + 1)
    ha, _ = np.histogram(a, bins=edges, density=True)
    hb, _ = np.histogram(b, bins=edges, density=True)
    width = edges[1] - edges[0]
    return float(np.minimum(ha, hb).sum() * width)


def main():
    print("=" * 60)
    print("ISIC2024 Phase 0A: FD distribution analysis")
    print("=" * 60)

    print(f"Loading {CSV_PATH}")
    df = pd.read_csv(CSV_PATH)
    print(f"Total rows: {len(df)}")

    assert "fd_raw" in df.columns and "fd_norm" in df.columns, "CSV missing fd_raw/fd_norm columns"
    assert "target" in df.columns, "CSV missing target column"
    assert "isic_id" in df.columns, "CSV missing isic_id column"

    # Verify no NaN/inf in FD
    nan_raw = df["fd_raw"].isna().sum()
    nan_norm = df["fd_norm"].isna().sum()
    inf_raw = np.isinf(df["fd_raw"]).sum()
    print(f"NaN in fd_raw: {nan_raw}, fd_norm: {nan_norm}, inf in fd_raw: {inf_raw}")
    assert nan_raw == 0 and nan_norm == 0 and inf_raw == 0, "FD column has NaN/inf -- data issue"

    # Build filename column for image existence checks
    if "image" not in df.columns:
        df["image"] = df["isic_id"].astype(str) + ".jpg"
    df["abs_path"] = df["image"].apply(lambda n: os.path.join(IMG_DIR, n))

    n_before = len(df)
    df = df[df["abs_path"].apply(os.path.isfile)].reset_index(drop=True)
    n_after = len(df)
    print(f"Images on disk: {n_after} / {n_before}")
    if n_after < n_before:
        print(f"WARNING: {n_before - n_after} images missing on disk -- excluded from analysis")

    # Class distribution
    n_neg = int((df["target"] == 0).sum())
    n_pos = int((df["target"] == 1).sum())
    print(f"\nTarget distribution:")
    print(f"  benign  (target=0): {n_neg} ({100*n_neg/len(df):.1f}%)")
    print(f"  malign. (target=1): {n_pos} ({100*n_pos/len(df):.1f}%)")

    fd_raw_pos = df.loc[df["target"] == 1, "fd_raw"].values
    fd_raw_neg = df.loc[df["target"] == 0, "fd_raw"].values
    fd_norm_pos = df.loc[df["target"] == 1, "fd_norm"].values
    fd_norm_neg = df.loc[df["target"] == 0, "fd_norm"].values

    pos_mean, pos_std, pos_med = fd_raw_pos.mean(), fd_raw_pos.std(), float(np.median(fd_raw_pos))
    neg_mean, neg_std, neg_med = fd_raw_neg.mean(), fd_raw_neg.std(), float(np.median(fd_raw_neg))
    pooled_std = np.sqrt(((len(fd_raw_pos) - 1) * pos_std ** 2 + (len(fd_raw_neg) - 1) * neg_std ** 2) /
                         (len(fd_raw_pos) + len(fd_raw_neg) - 2))
    cohens_d = (pos_mean - neg_mean) / pooled_std

    ks_stat, ks_p = ks_2samp(fd_raw_pos, fd_raw_neg)
    overlap = histogram_overlap(fd_raw_pos, fd_raw_neg)

    if abs(cohens_d) > 0.8:
        d_label = "large"
    elif abs(cohens_d) > 0.5:
        d_label = "medium"
    elif abs(cohens_d) > 0.2:
        d_label = "small"
    else:
        d_label = "negligible"

    # Train/test split sanity
    train_df, test_df = train_test_split(df, train_size=0.8, random_state=62, stratify=df["target"])
    train_fd_mean, train_fd_std = train_df["fd_raw"].mean(), train_df["fd_raw"].std()
    test_fd_mean, test_fd_std = test_df["fd_raw"].mean(), test_df["fd_raw"].std()
    train_test_diff = abs(train_fd_mean - test_fd_mean)
    train_pos_mean = train_df.loc[train_df["target"] == 1, "fd_raw"].mean()
    test_pos_mean = test_df.loc[test_df["target"] == 1, "fd_raw"].mean()
    train_neg_mean = train_df.loc[train_df["target"] == 0, "fd_raw"].mean()
    test_neg_mean = test_df.loc[test_df["target"] == 0, "fd_raw"].mean()

    # Plot histograms
    plt.figure(figsize=(10, 5))
    bins = np.linspace(df["fd_raw"].min(), df["fd_raw"].max(), 40)
    plt.hist(fd_raw_neg, bins=bins, alpha=0.55, label=f"benign (n={len(fd_raw_neg)})", color="steelblue", density=True)
    plt.hist(fd_raw_pos, bins=bins, alpha=0.55, label=f"malignant (n={len(fd_raw_pos)})", color="crimson", density=True)
    plt.axvline(neg_mean, color="steelblue", linestyle="--", linewidth=1)
    plt.axvline(pos_mean, color="crimson", linestyle="--", linewidth=1)
    plt.xlabel("Fractal dimension (raw)")
    plt.ylabel("Density")
    plt.title(f"ISIC2024 FD per class | Cohen's d = {cohens_d:.3f} ({d_label})")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(HIST_PLOT, dpi=150)
    plt.close()
    print(f"\nHistogram saved: {HIST_PLOT}")

    # Build report
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    report = f"""=== ISIC2024 PHASE 0A: FD DISTRIBUTION ANALYSIS ===
Date: {now}

Dataset:
  Source CSV:          {CSV_PATH}
  Image dir:           {IMG_DIR}
  Total rows in CSV:   {n_before}
  Images on disk:      {n_after}
  Used for analysis:   {len(df)}

Target distribution:
  benign  (target=0):  {n_neg} ({100*n_neg/len(df):.1f}%)
  malign. (target=1):  {n_pos} ({100*n_pos/len(df):.1f}%)

Global FD (raw):
  Mean:                {df['fd_raw'].mean():.4f}
  Std:                 {df['fd_raw'].std():.4f}
  Min/Max:             {df['fd_raw'].min():.4f} / {df['fd_raw'].max():.4f}
  NaN count:           {nan_raw}
  Inf count:           {inf_raw}

Per-class FD (raw):
  benign:              mean={neg_mean:.4f}, std={neg_std:.4f}, median={neg_med:.4f}, n={len(fd_raw_neg)}
  malignant:           mean={pos_mean:.4f}, std={pos_std:.4f}, median={pos_med:.4f}, n={len(fd_raw_pos)}
  Pooled std:          {pooled_std:.4f}
  Cohen's d:           {cohens_d:.4f} ({d_label})
  KS statistic:        {ks_stat:.4f}
  KS p-value:          {ks_p:.6f}
  Histogram overlap:   {overlap:.4f} (1.0 = identical, 0.0 = disjoint)

Per-class FD (normalized):
  benign:              mean={fd_norm_neg.mean():.4f}, std={fd_norm_neg.std():.4f}
  malignant:           mean={fd_norm_pos.mean():.4f}, std={fd_norm_pos.std():.4f}

Train/test split sanity (random_state=62, 80/20 stratified):
  Train n:             {len(train_df)}
  Test  n:             {len(test_df)}
  Train FD mean:       {train_fd_mean:.4f} (std={train_fd_std:.4f})
  Test  FD mean:       {test_fd_mean:.4f} (std={test_fd_std:.4f})
  Abs diff (mean):     {train_test_diff:.4f}
  Train pos mean:      {train_pos_mean:.4f}  (test pos mean: {test_pos_mean:.4f})
  Train neg mean:      {train_neg_mean:.4f}  (test neg mean: {test_neg_mean:.4f})

Decision rule:
  Cohen's |d| < 0.2:   FD does NOT meaningfully separate classes -> note and proceed
  Cohen's |d| > 0.5:   good separation -> promising for FDR
  Otherwise:           moderate separation

Verdict: |d|={abs(cohens_d):.3f} ({d_label}). {"Promising for FDR" if abs(cohens_d) > 0.5 else "Marginal -- FDR may still help as structural regularizer" if abs(cohens_d) > 0.2 else "Negligible -- proceed but don't expect strong FD signal"}.

Outputs:
  Histogram plot:      {HIST_PLOT}
  This report:         {OUT_TXT}
"""
    print("\n" + report)
    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"Report saved: {OUT_TXT}")


if __name__ == "__main__":
    main()
