#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""HAM10000 v2 Phase 0A: Data preparation & leakage analysis.

Tasks:
1. Load ham10000_with_fd.csv and HAM10000_metadata.csv.
2. Merge on image_id to add lesion_id.
3. Quantify duplicates per lesion_id (multiple images per lesion).
4. Prepare BOTH split variants and save them to disk:
   - Variant A: standard stratified split (80/20 train/test, 10% val of train, 5% labeled)
   - Variant B: GroupShuffleSplit by lesion_id (no leakage of duplicates)
5. Verify no lesion_id overlap between train and test in Variant B.
6. Compare FD distributions between train and test for both variants.

Output:
- F:/datasets/SkinCancer/ham10000_with_fd_lesions.csv (FD + lesion_id, single source of truth)
- F:/datasets/SkinCancer/ham10000_split_varA.csv (image_id, lesion_id, target, fd_norm, split, role)
- F:/datasets/SkinCancer/ham10000_split_varB.csv (same schema, group-aware)
- ham10000_fdr/saved_metrics/phase0a_data_preparation.txt (report)
"""

import os, sys, datetime
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedShuffleSplit, GroupShuffleSplit

DATA_PATH = "F:/datasets/SkinCancer"
FD_CSV = os.path.join(DATA_PATH, "ham10000_with_fd.csv")
META_CSV = os.path.join(DATA_PATH, "HAM10000_metadata.csv")

MERGED_CSV = os.path.join(DATA_PATH, "ham10000_with_fd_lesions.csv")
SPLIT_A_CSV = os.path.join(DATA_PATH, "ham10000_split_varA.csv")
SPLIT_B_CSV = os.path.join(DATA_PATH, "ham10000_split_varB.csv")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HAM_ROOT = os.path.join(PROJECT_ROOT, "ham10000_fdr")
METRICS_DIR = os.path.join(HAM_ROOT, "saved_metrics")
os.makedirs(METRICS_DIR, exist_ok=True)
REPORT_PATH = os.path.join(METRICS_DIR, "phase0a_data_preparation.txt")

LABELED_FRACTION = 0.05
TRAIN_TEST_FRAC = 0.8
VAL_OF_TRAIN_FRAC = 0.10
RANDOM_STATE = 62


def fmt_pct(part, total):
    return f"{part} ({100 * part / max(1, total):.1f}%)"


def split_variant_a(df):
    """Standard stratified random split."""
    train_df, test_df = train_test_split(
        df, train_size=TRAIN_TEST_FRAC, random_state=RANDOM_STATE,
        stratify=df["label_idx"]
    )
    train_final_df, val_df = train_test_split(
        train_df, test_size=VAL_OF_TRAIN_FRAC, random_state=RANDOM_STATE,
        stratify=train_df["label_idx"]
    )

    n_labeled = max(1, int(LABELED_FRACTION * len(train_final_df)))
    sss = StratifiedShuffleSplit(n_splits=1, train_size=n_labeled, random_state=RANDOM_STATE)
    idx = np.arange(len(train_final_df))
    labeled_idx, _ = next(sss.split(idx, train_final_df["label_idx"].to_numpy()))

    out = train_final_df.copy()
    out["split"] = "train"
    out["role"] = "unlabeled"
    out.iloc[labeled_idx, out.columns.get_loc("role")] = "labeled"

    val_marked = val_df.copy()
    val_marked["split"] = "val"
    val_marked["role"] = "eval"

    test_marked = test_df.copy()
    test_marked["split"] = "test"
    test_marked["role"] = "eval"

    return pd.concat([out, val_marked, test_marked], ignore_index=True), {
        "train_final": len(train_final_df),
        "val": len(val_df),
        "test": len(test_df),
        "labeled": int(n_labeled),
        "unlabeled": len(train_final_df) - int(n_labeled),
    }


def split_variant_b(df):
    """Leak-free split: GroupShuffleSplit by lesion_id.

    All images of the same lesion stay in the same partition.
    Stratification on label is not directly supported by GroupShuffleSplit,
    so we verify resulting class balance and note any deviation.
    """
    groups = df["lesion_id"].to_numpy()

    # 80/20 train/test by group
    gss1 = GroupShuffleSplit(n_splits=1, train_size=TRAIN_TEST_FRAC, random_state=RANDOM_STATE)
    train_idx, test_idx = next(gss1.split(df, groups=groups))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    # Verify no lesion overlap
    train_lesions = set(train_df["lesion_id"].unique())
    test_lesions = set(test_df["lesion_id"].unique())
    assert len(train_lesions & test_lesions) == 0, "Lesion overlap between train and test!"

    # 90/10 train_final/val by group inside train
    gss2 = GroupShuffleSplit(n_splits=1, test_size=VAL_OF_TRAIN_FRAC, random_state=RANDOM_STATE)
    tf_idx, val_idx = next(gss2.split(train_df, groups=train_df["lesion_id"].to_numpy()))
    train_final_df = train_df.iloc[tf_idx].reset_index(drop=True)
    val_df = train_df.iloc[val_idx].reset_index(drop=True)

    tf_lesions = set(train_final_df["lesion_id"].unique())
    val_lesions = set(val_df["lesion_id"].unique())
    assert len(tf_lesions & val_lesions) == 0, "Lesion overlap between train_final and val!"
    assert len(tf_lesions & test_lesions) == 0, "Lesion overlap between train_final and test!"

    # Labeled: stratified by label inside train_final, keeping group integrity
    # (with 5% sampling of images, lesion-level integrity is preserved automatically
    # because labeled is a subset of train_final which already has no lesion overlap with val/test)
    n_labeled = max(1, int(LABELED_FRACTION * len(train_final_df)))
    sss = StratifiedShuffleSplit(n_splits=1, train_size=n_labeled, random_state=RANDOM_STATE)
    idx = np.arange(len(train_final_df))
    labeled_idx, _ = next(sss.split(idx, train_final_df["label_idx"].to_numpy()))

    out = train_final_df.copy()
    out["split"] = "train"
    out["role"] = "unlabeled"
    out.iloc[labeled_idx, out.columns.get_loc("role")] = "labeled"

    val_marked = val_df.copy()
    val_marked["split"] = "val"
    val_marked["role"] = "eval"

    test_marked = test_df.copy()
    test_marked["split"] = "test"
    test_marked["role"] = "eval"

    return pd.concat([out, val_marked, test_marked], ignore_index=True), {
        "train_final": len(train_final_df),
        "val": len(val_df),
        "test": len(test_df),
        "labeled": int(n_labeled),
        "unlabeled": len(train_final_df) - int(n_labeled),
        "train_lesions": len(tf_lesions),
        "val_lesions": len(val_lesions),
        "test_lesions": len(test_lesions),
    }


def class_dist(df, name=""):
    pos = int((df["label_idx"] == 1).sum())
    neg = int((df["label_idx"] == 0).sum())
    return f"{name}: pos={pos}, neg={neg} ({100*pos/max(1,len(df)):.1f}% positive)"


def fd_summary(df, name):
    return f"{name}: mean={df['fd_raw'].mean():.4f}, std={df['fd_raw'].std():.4f}, n={len(df)}"


def main():
    print("=" * 60)
    print("HAM10000 v2 Phase 0A: Data preparation & leakage analysis")
    print("=" * 60)

    print(f"\nLoading {FD_CSV}")
    fd_df = pd.read_csv(FD_CSV)
    print(f"FD CSV rows: {len(fd_df)}")

    print(f"Loading {META_CSV}")
    meta_df = pd.read_csv(META_CSV)
    print(f"Metadata rows: {len(meta_df)}")

    # Merge on image_id; bring in lesion_id and other metadata
    merged = fd_df.merge(meta_df[["image_id", "lesion_id"]], on="image_id", how="left")
    n_missing_lesion = merged["lesion_id"].isna().sum()
    print(f"\nAfter merge: {len(merged)} rows, missing lesion_id: {n_missing_lesion}")
    assert n_missing_lesion == 0, "Some image_id failed to merge with lesion metadata"

    merged.to_csv(MERGED_CSV, index=False)
    print(f"Saved merged CSV: {MERGED_CSV}")

    # Lesion-level analysis
    n_unique_lesions = merged["lesion_id"].nunique()
    n_total = len(merged)
    images_per_lesion = merged.groupby("lesion_id").size()
    duplicate_lesion_count = (images_per_lesion > 1).sum()
    images_in_duplicate_lesions = int(images_per_lesion[images_per_lesion > 1].sum())

    dup_buckets = images_per_lesion.value_counts().sort_index()

    print(f"\n=== Lesion-level analysis ===")
    print(f"Total images:        {n_total}")
    print(f"Unique lesion_ids:   {n_unique_lesions}")
    print(f"Lesions with >1 img: {duplicate_lesion_count} ({100*duplicate_lesion_count/n_unique_lesions:.1f}%)")
    print(f"Images in duplicate lesions: {images_in_duplicate_lesions} ({100*images_in_duplicate_lesions/n_total:.1f}%)")

    # Per-class duplicate breakdown
    pos_lesions = merged[merged["label_idx"] == 1].groupby("lesion_id").size()
    neg_lesions = merged[merged["label_idx"] == 0].groupby("lesion_id").size()
    pos_dup = (pos_lesions > 1).sum()
    neg_dup = (neg_lesions > 1).sum()

    # Build splits
    print(f"\n=== Variant A (standard stratified split) ===")
    df_for_split = merged[["image_id", "filename", "dx", "label_idx", "fd_raw", "fd_norm", "lesion_id"]].copy()
    var_a_df, var_a_sizes = split_variant_a(df_for_split)
    var_a_df.to_csv(SPLIT_A_CSV, index=False)
    print(f"Saved: {SPLIT_A_CSV}")
    print(f"Sizes: {var_a_sizes}")

    print(f"\n=== Variant B (leak-free GroupShuffleSplit by lesion_id) ===")
    var_b_df, var_b_sizes = split_variant_b(df_for_split)
    var_b_df.to_csv(SPLIT_B_CSV, index=False)
    print(f"Saved: {SPLIT_B_CSV}")
    print(f"Sizes: {var_b_sizes}")

    # Per-variant per-split class & FD stats
    def per_split_stats(df, varname):
        train_lab = df[(df["split"] == "train") & (df["role"] == "labeled")]
        train_unlab = df[(df["split"] == "train") & (df["role"] == "unlabeled")]
        val = df[df["split"] == "val"]
        test = df[df["split"] == "test"]
        lines = [f"  {varname}:"]
        for nm, sub in [("labeled", train_lab), ("unlabeled", train_unlab), ("val", val), ("test", test)]:
            lines.append(f"    {class_dist(sub, nm)}")
        for nm, sub in [("labeled", train_lab), ("unlabeled", train_unlab), ("val", val), ("test", test)]:
            lines.append(f"    {fd_summary(sub, nm + ' FD')}")
        return "\n".join(lines)

    var_a_stats = per_split_stats(var_a_df, "Variant A")
    var_b_stats = per_split_stats(var_b_df, "Variant B")

    # Verify lesion overlap
    def overlap_check(df):
        tr = set(df[df["split"] == "train"]["lesion_id"].unique())
        va = set(df[df["split"] == "val"]["lesion_id"].unique())
        te = set(df[df["split"] == "test"]["lesion_id"].unique())
        return {
            "train_val_overlap": len(tr & va),
            "train_test_overlap": len(tr & te),
            "val_test_overlap": len(va & te),
        }

    var_a_overlap = overlap_check(var_a_df)
    var_b_overlap = overlap_check(var_b_df)

    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    report = f"""=== HAM10000 v2 PHASE 0A: DATA PREPARATION & LEAKAGE ANALYSIS ===
Date: {now}

Source files:
  FD CSV:       {FD_CSV} ({len(fd_df)} rows)
  Metadata:     {META_CSV} ({len(meta_df)} rows)
  Merged out:   {MERGED_CSV}

Lesion-level analysis:
  Total images:                 {n_total}
  Unique lesion_ids:            {n_unique_lesions}
  Lesions with multiple images: {duplicate_lesion_count} ({100*duplicate_lesion_count/n_unique_lesions:.1f}%)
  Images in duplicate lesions:  {images_in_duplicate_lesions} ({100*images_in_duplicate_lesions/n_total:.1f}%)
  Distribution images-per-lesion:
{chr(10).join(f"    {k} images: {v} lesions" for k, v in dup_buckets.items())}

Per-class duplicate breakdown:
  Melanoma lesions with multiple images:    {pos_dup} / {len(pos_lesions)} ({100*pos_dup/max(1,len(pos_lesions)):.1f}%)
  Non-melanoma lesions with multiple images: {neg_dup} / {len(neg_lesions)} ({100*neg_dup/max(1,len(neg_lesions)):.1f}%)

Class distribution (whole dataset):
  Melanoma (positive): {(merged['label_idx'] == 1).sum()} ({100*(merged['label_idx'] == 1).mean():.1f}%)
  Rest (negative):     {(merged['label_idx'] == 0).sum()} ({100*(merged['label_idx'] == 0).mean():.1f}%)

=== Variant A (standard stratified split, random_state={RANDOM_STATE}) ===
Sizes:
  train_final: {var_a_sizes['train_final']}
  val:         {var_a_sizes['val']}
  test:        {var_a_sizes['test']}
  labeled:     {var_a_sizes['labeled']} (5% of train_final)
  unlabeled:   {var_a_sizes['unlabeled']}
{var_a_stats}
Lesion-id overlap:
  train_val:  {var_a_overlap['train_val_overlap']} lesions
  train_test: {var_a_overlap['train_test_overlap']} lesions  <-- LEAKAGE
  val_test:   {var_a_overlap['val_test_overlap']} lesions

=== Variant B (GroupShuffleSplit by lesion_id, random_state={RANDOM_STATE}) ===
Sizes:
  train_final: {var_b_sizes['train_final']} ({var_b_sizes['train_lesions']} lesions)
  val:         {var_b_sizes['val']} ({var_b_sizes['val_lesions']} lesions)
  test:        {var_b_sizes['test']} ({var_b_sizes['test_lesions']} lesions)
  labeled:     {var_b_sizes['labeled']} (5% of train_final)
  unlabeled:   {var_b_sizes['unlabeled']}
{var_b_stats}
Lesion-id overlap:
  train_val:  {var_b_overlap['train_val_overlap']} lesions
  train_test: {var_b_overlap['train_test_overlap']} lesions
  val_test:   {var_b_overlap['val_test_overlap']} lesions
  Verdict:    {"OK -- no lesion leakage" if all(v == 0 for v in var_b_overlap.values()) else "ERROR -- leakage detected"}

Outputs:
  Merged FD+lesion CSV:  {MERGED_CSV}
  Variant A split CSV:   {SPLIT_A_CSV}
  Variant B split CSV:   {SPLIT_B_CSV}
  This report:           {REPORT_PATH}

Schema of split CSVs (for downstream scripts):
  image_id, filename, dx, label_idx, fd_raw, fd_norm, lesion_id, split, role
  - split:  one of {{train, val, test}}
  - role:   one of {{labeled, unlabeled, eval}}
"""
    print("\n" + report)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"Report saved: {REPORT_PATH}")


if __name__ == "__main__":
    main()
