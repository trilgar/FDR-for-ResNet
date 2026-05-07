#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ISIC2024 Phase 4: Refinement — Dense Lambda Sweep on Decoder-Based FDR.

Phase 3 found decoder-based FDR with lambda=5.0 as best (mean=0.701, std=0.019,
beats baseline by +0.052). Phase 4 refines around this sweet spot.

Lambda values: [3.0, 4.0, 6.0, 7.0, 8.0] -- skipping 5.0 (already done in Phase 3
with 5 seeds, results imported into the summary). 5 new lambdas x 5 seeds = 25 runs.

Goal: precisely locate the optimum between Phase 3's lambda=5 (mean=0.701) and
lambda=10 (mean=0.693). Compare across all phases head-to-head.
"""

import os, gc, datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import Dataset, DataLoader, Subset

from lightning import LightningModule, LightningDataModule, Trainer, seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from torchvision import transforms, models
from sklearn.model_selection import train_test_split, StratifiedShuffleSplit
from sklearn.metrics import classification_report, fbeta_score
from torchmetrics import FBetaScore
from PIL import Image

# Reuse model + dataset components from Phase 3 (decoder-FDR architecture)
from isic2024_fdr.experiments.phase3_decoder_fdr import (
    ISIC2024DataModule, LitFractalAE, plot_and_save,
    DATA_PATH, IMG_DIR, CSV_PATH,
    IMG_SIZE, BATCH_SIZE, NUM_CLASSES, NUM_EPOCHS, LR,
    LABELED_FRACTION, RC_RATE,
    ISIC_ROOT, MODELS_DIR, PLOTS_DIR, METRICS_DIR,
)

# =======================
# Phase 4 config
# =======================
LAMBDA_VALUES = [3.0, 4.0, 6.0, 7.0, 8.0]
SEEDS = [10, 42, 123, 7, 2024]


def run_experiment(lambda_fd, seed, dm):
    print(f"\n{'='*60}")
    print(f"ISIC2024 PHASE 4 (DECODER, DENSE)    LAMBDA = {lambda_fd}    SEED = {seed}")
    print(f"{'='*60}\n")

    seed_everything(seed, workers=True)

    model_name = f"isic_phase4_dense_l{lambda_fd}_s{seed}"

    model = LitFractalAE(
        lambda_fd=lambda_fd, rc_rate=RC_RATE, lr=LR,
        ce_weights=getattr(dm, "ce_weights", None)
    )
    model.hparams.model_name = model_name
    model.hparams.seed = seed

    ckpt = ModelCheckpoint(
        dirpath=MODELS_DIR,
        filename=model_name + "-{epoch:02d}",
        monitor="val/f2", mode="max", save_top_k=1
    )
    logger = CSVLogger(MODELS_DIR, name=f"lightning_logs_{model_name}")

    trainer = Trainer(
        max_epochs=NUM_EPOCHS,
        accelerator="gpu",
        devices=1,
        callbacks=[ckpt],
        logger=logger,
        precision="16-mixed",
        deterministic=True,
    )

    trainer.fit(model, dm)
    trainer.test(model, datamodule=dm, ckpt_path=ckpt.best_model_path if ckpt.best_model_path else "best")

    plot_and_save(model.val_f2_hist, f"Val F2 (P4 dense, lam={lambda_fd}, seed={seed})", "F2",
                  os.path.join(PLOTS_DIR, f"{model_name}_val_f2.png"))
    plot_and_save(model.train_loss_hist, f"Train Loss (P4 dense, lam={lambda_fd}, seed={seed})", "Loss",
                  os.path.join(PLOTS_DIR, f"{model_name}_train_loss.png"))
    plot_and_save(model.val_loss_hist, f"Val Loss (P4 dense, lam={lambda_fd}, seed={seed})", "Loss",
                  os.path.join(PLOTS_DIR, f"{model_name}_val_loss.png"))

    f2_pos = getattr(model, '_test_f2_pos', 0.0)
    f2_macro = getattr(model, '_test_f2_macro', 0.0)
    report = getattr(model, '_test_report', '')

    lines = report.strip().split('\n')
    prec, rec = 0.0, 0.0
    for line in lines:
        if 'malignant' in line:
            parts = line.split()
            try:
                prec = float(parts[1])
                rec = float(parts[2])
            except (IndexError, ValueError):
                pass
            break

    result = {
        'lambda': lambda_fd,
        'seed': seed,
        'f2_pos': f2_pos,
        'f2_macro': f2_macro,
        'precision': prec,
        'recall': rec,
    }

    del model, trainer
    gc.collect()
    torch.cuda.empty_cache()

    return result


def aggregate(all_results, baseline_mean):
    by_lambda = {}
    for r in all_results:
        by_lambda.setdefault(r['lambda'], []).append(r['f2_pos'])

    lambda_summary = []
    beats_count = 0
    for lam in sorted(by_lambda.keys()):
        vals = np.array(by_lambda[lam])
        mu, sd_ = vals.mean(), vals.std()
        beats = mu > baseline_mean
        if beats:
            beats_count += 1
        lambda_summary.append({
            'lambda': lam, 'mean': mu, 'std': sd_, 'n': len(vals), 'beats': beats,
            'delta': mu - baseline_mean,
        })
    return lambda_summary, beats_count


def main():
    assert torch.cuda.is_available(), "CUDA is NOT available. STOPPING."
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    dm = ISIC2024DataModule(batch_size=BATCH_SIZE)
    dm.prepare_data()
    dm.setup()

    BASELINE_MEAN = 0.6488  # from Phase 0B

    results_path = os.path.join(METRICS_DIR, "phase4_dense_results.csv")
    completed = set()
    all_results = []
    header = "lambda,seed,f2_pos,f2_macro,precision,recall\n"

    if os.path.exists(results_path):
        try:
            existing = pd.read_csv(results_path)
            for _, row in existing.iterrows():
                key = (float(row['lambda']), int(row['seed']))
                completed.add(key)
                all_results.append({
                    'lambda': float(row['lambda']),
                    'seed': int(row['seed']),
                    'f2_pos': float(row['f2_pos']),
                    'f2_macro': float(row['f2_macro']),
                    'precision': float(row['precision']),
                    'recall': float(row['recall']),
                })
            print(f"[resume] Found {len(completed)} completed (lambda, seed) pairs.")
        except Exception as e:
            print(f"[resume] Could not parse CSV ({e}); starting fresh.")
            completed = set()
            all_results = []
            with open(results_path, "w", encoding="utf-8") as f:
                f.write(header)
    else:
        with open(results_path, "w", encoding="utf-8") as f:
            f.write(header)

    total = len(LAMBDA_VALUES) * len(SEEDS)
    done = len(completed)
    print(f"\nTotal runs: {total}, already completed: {done}, remaining: {total - done}")

    for lam in LAMBDA_VALUES:
        for sd in SEEDS:
            if (lam, sd) in completed:
                print(f"[skip] lambda={lam}, seed={sd} already completed")
                continue

            r = run_experiment(lam, sd, dm)
            all_results.append(r)

            with open(results_path, "a", encoding="utf-8") as f:
                f.write(f"{r['lambda']},{r['seed']},{r['f2_pos']:.4f},{r['f2_macro']:.4f},"
                        f"{r['precision']:.4f},{r['recall']:.4f}\n")

    # =======================
    # Import lambda=5.0 results from Phase 3 for combined table
    # =======================
    phase3_csv = os.path.join(METRICS_DIR, "phase3_decoder_fdr_results.csv")
    combined_results = list(all_results)
    if os.path.isfile(phase3_csv):
        p3 = pd.read_csv(phase3_csv)
        p3_l5 = p3[p3["lambda"].astype(float) == 5.0]
        for _, row in p3_l5.iterrows():
            combined_results.append({
                'lambda': float(row['lambda']),
                'seed': int(row['seed']),
                'f2_pos': float(row['f2_pos']),
                'f2_macro': float(row['f2_macro']),
                'precision': float(row['precision']),
                'recall': float(row['recall']),
            })

    # Aggregate & verdict
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    lambda_summary, beats_count = aggregate(combined_results, BASELINE_MEAN)

    # Find peak lambda
    best_ls = max(lambda_summary, key=lambda x: x['mean'])

    table_lines = []
    table_lines.append("| Lambda | Seed | F2 (pos) | Macro F2 | Precision | Recall |")
    table_lines.append("|--------|------|----------|----------|-----------|--------|")
    for r in sorted(combined_results, key=lambda x: (x['lambda'], x['seed'])):
        table_lines.append(
            f"| {r['lambda']:<6} | {r['seed']:<4} | {r['f2_pos']:.3f}    | "
            f"{r['f2_macro']:.3f}    | {r['precision']:.3f}     | {r['recall']:.3f}  |"
        )

    summary_lines = []
    summary_lines.append(f"\nPer-lambda means (vs baseline mean {BASELINE_MEAN:.4f}):")
    summary_lines.append("| Lambda | Mean F2 | Std    | Delta   | Beats baseline? |")
    summary_lines.append("|--------|---------|--------|---------|-----------------|")
    for ls in lambda_summary:
        marker = " <-- PEAK" if ls['lambda'] == best_ls['lambda'] else ""
        summary_lines.append(
            f"| {ls['lambda']:<6} | {ls['mean']:.4f}  | {ls['std']:.4f} | "
            f"{ls['delta']:+.4f} | {'YES' if ls['beats'] else 'no':<15} |{marker}"
        )

    summary = f"""=== ISIC2024 PHASE 4: DENSE LAMBDA SWEEP (DECODER FDR) ===
Date: {now}
Architecture: classifier on full z (512); FD regressor (Conv2d-based) on decoder d2 (128-ch).
Phase 4 lambda values: {LAMBDA_VALUES}
Plus lambda=5.0 imported from Phase 3.
Seeds: {SEEDS} (5 seeds for tighter statistics)
Baseline mean F2 (Phase 0B): {BASELINE_MEAN:.4f}

Per-run results (combined Phase 4 + Phase 3 lambda=5):
{chr(10).join(table_lines)}
{chr(10).join(summary_lines)}

Lambdas beating baseline: {beats_count} / {len(lambda_summary)}
Peak: lambda={best_ls['lambda']}, mean={best_ls['mean']:.4f}, std={best_ls['std']:.4f}, delta={best_ls['delta']:+.4f}
"""
    print(summary)

    with open(os.path.join(METRICS_DIR, "phase4_dense_summary.txt"), "w", encoding="utf-8") as f:
        f.write(summary)

    with open(os.path.join(METRICS_DIR, "MASTER_LOG.txt"), "a", encoding="utf-8") as f:
        f.write(f"[{now}] ISIC Phase 4 (Dense Decoder FDR Sweep): peak lambda={best_ls['lambda']} "
                f"mean={best_ls['mean']:.4f}+-{best_ls['std']:.4f} delta={best_ls['delta']:+.4f}. "
                f"{beats_count}/{len(lambda_summary)} lambdas beat baseline ({BASELINE_MEAN:.4f}).\n")

    print(f"\nISIC2024 Phase 4 complete. Peak: lambda={best_ls['lambda']}, mean={best_ls['mean']:.4f}")


if __name__ == "__main__":
    main()
