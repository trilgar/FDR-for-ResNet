#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""HAM10000 Phase 0A: FD preprocessing & dataset verification.

Computes box-counting fractal dimension for every image in HAM10000 with
adaptive threshold (image mean). Outputs ham10000_with_fd.csv with columns:
image_id, dx, label_idx, fd_raw, fd_norm.

Also reports class distribution, per-class FD statistics, Cohen's d, and
verifies absence of domain shift (FD distributions across random splits).
"""

import os, sys, datetime
import numpy as np
import pandas as pd
import torch
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
from sklearn.model_selection import train_test_split

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)
from fd_functions import box_counting

DATA_PATH = "F:/datasets/SkinCancer"
IMG_DIR = os.path.join(DATA_PATH, "images")
METADATA_CSV = os.path.join(DATA_PATH, "HAM10000_metadata.csv")
OUT_CSV = os.path.join(DATA_PATH, "ham10000_with_fd.csv")

IMG_SIZE = (512, 512)

HAM_ROOT = os.path.join(PROJECT_ROOT, "ham10000_fdr")
METRICS_DIR = os.path.join(HAM_ROOT, "saved_metrics")
os.makedirs(METRICS_DIR, exist_ok=True)
STATS_OUT = os.path.join(METRICS_DIR, "phase0a_fd_preprocessing_stats.txt")


def main():
    print("=" * 60)
    print("HAM10000 Phase 0A: FD preprocessing")
    print("=" * 60)

    if os.path.isfile(OUT_CSV):
        print(f"[skip] Found existing {OUT_CSV}, loading instead of recomputing FD.")
        df = pd.read_csv(OUT_CSV)
        print(f"Loaded {len(df)} rows.")
        fd_mean = df["fd_raw"].mean()
        fd_std = df["fd_raw"].std()
    else:
        print(f"Loading {METADATA_CSV}")
        df = pd.read_csv(METADATA_CSV)
        print(f"Total rows in metadata: {len(df)}")
        print(f"\nDiagnosis distribution:\n{df['dx'].value_counts()}")

        df["label_idx"] = (df["dx"] == "mel").astype(int)
        print(f"\nBinary label distribution:")
        print(f"  positive (mel):     {(df['label_idx'] == 1).sum()}")
        print(f"  negative (rest):    {(df['label_idx'] == 0).sum()}")

        df["filename"] = df["image_id"].astype(str) + ".jpg"
        df["abs_path"] = df["filename"].apply(lambda n: os.path.join(IMG_DIR, n))
        before = len(df)
        df = df[df["abs_path"].apply(os.path.isfile)].reset_index(drop=True)
        print(f"\nAfter filtering missing files: {len(df)} / {before}")

        preprocess_transform = transforms.Compose([
            transforms.Resize(IMG_SIZE),
            transforms.ToTensor(),
        ])

        fd_raw = []
        print(f"\nComputing FD for {len(df)} images at {IMG_SIZE}...")
        for _, row in tqdm(df.iterrows(), total=len(df), desc="FD"):
            try:
                img = Image.open(row["abs_path"])
                if img.mode != "RGB":
                    img = img.convert("RGB")
                img_t = preprocess_transform(img)
                thr = img_t.mean().item()
                fd = box_counting(img_t, threshold=thr)
                fd_raw.append(fd)
            except Exception as e:
                print(f"  Error on {row['filename']}: {e}")
                fd_raw.append(np.nan)

        df["fd_raw"] = fd_raw
        df = df.dropna(subset=["fd_raw"]).reset_index(drop=True)
        print(f"Valid images after FD: {len(df)}")

        fd_mean = df["fd_raw"].mean()
        fd_std = df["fd_raw"].std()
        df["fd_norm"] = (df["fd_raw"] - fd_mean) / fd_std
        print(f"\nGlobal FD stats: mean={fd_mean:.4f}, std={fd_std:.4f}")

        out = df[["image_id", "filename", "dx", "label_idx", "fd_raw", "fd_norm"]]
        out.to_csv(OUT_CSV, index=False)
        print(f"\nSaved: {OUT_CSV} ({len(out)} rows)")

    pos = df[df["label_idx"] == 1]["fd_raw"].values
    neg = df[df["label_idx"] == 0]["fd_raw"].values

    pos_mean, pos_std = pos.mean(), pos.std()
    neg_mean, neg_std = neg.mean(), neg.std()
    pooled_std = np.sqrt(((len(pos) - 1) * pos_std ** 2 + (len(neg) - 1) * neg_std ** 2) /
                         (len(pos) + len(neg) - 2))
    cohens_d = (pos_mean - neg_mean) / pooled_std

    train_df, test_df = train_test_split(df, train_size=0.8, random_state=62, stratify=df["label_idx"])
    train_fd_mean, train_fd_std = train_df["fd_raw"].mean(), train_df["fd_raw"].std()
    test_fd_mean, test_fd_std = test_df["fd_raw"].mean(), test_df["fd_raw"].std()
    distribution_shift = abs(train_fd_mean - test_fd_mean)

    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    report = f"""=== HAM10000 PHASE 0A: FD PREPROCESSING STATS ===
Date: {now}

Dataset:
  Total images:        {len(df)}
  Image size:          {IMG_SIZE}
  Source:              HAM10000 (single-source ISIC archive)

Class distribution:
  positive (mel):      {(df['label_idx'] == 1).sum()} ({100 * (df['label_idx'] == 1).mean():.1f}%)
  negative (rest):     {(df['label_idx'] == 0).sum()} ({100 * (df['label_idx'] == 0).mean():.1f}%)

Global FD (raw):
  Mean:                {fd_mean:.4f}
  Std:                 {fd_std:.4f}
  Min/Max:             {df['fd_raw'].min():.4f} / {df['fd_raw'].max():.4f}

Per-class FD (raw):
  Positive (mel):      mean={pos_mean:.4f}, std={pos_std:.4f}, n={len(pos)}
  Negative (rest):     mean={neg_mean:.4f}, std={neg_std:.4f}, n={len(neg)}
  Cohen's d:           {cohens_d:.4f}
  Interpretation:      {"large" if abs(cohens_d) > 0.8 else "medium" if abs(cohens_d) > 0.5 else "small" if abs(cohens_d) > 0.2 else "negligible"}

Domain shift check (random 80/20 split, random_state=62):
  Train FD mean:       {train_fd_mean:.4f} (n={len(train_df)})
  Test  FD mean:       {test_fd_mean:.4f} (n={len(test_df)})
  Abs(diff mean):      {distribution_shift:.4f}
  Verdict:             {"OK — single-source, no domain shift" if distribution_shift < 0.01 else "potential shift, investigate"}

Output CSV: {OUT_CSV}
Columns: image_id, filename, dx, label_idx, fd_raw, fd_norm
"""
    print("\n" + report)
    with open(STATS_OUT, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"Stats saved to: {STATS_OUT}")


if __name__ == "__main__":
    main()
