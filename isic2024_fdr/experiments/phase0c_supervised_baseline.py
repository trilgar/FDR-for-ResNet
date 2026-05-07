#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ISIC2024 Phase 0C: Multi-seed supervised-only baseline.

Architecture: ResNet18 encoder + classifier head ONLY.
- NO decoder, NO reconstruction loss, NO unlabeled samples.
- Only labeled subset (~128 images) with CE loss.

Goal: scientific control — does the SSL/reconstruction signal in Phase 0B
actually contribute, or is the labeled subset alone sufficient?

Same train/val/test split and same labeled subset as Phase 0B for fair comparison.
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

# =======================
# Config (matches Phase 0B for fair comparison)
# =======================
DATA_PATH = "F:/datasets/ISIC2024"
IMG_DIR = os.path.join(DATA_PATH, "train-image", "image")
CSV_PATH = os.path.join(DATA_PATH, "train-metadata-balanced_with_fd.csv")

IMG_SIZE = (512, 512)
BATCH_SIZE = 16
NUM_CLASSES = 2
NUM_EPOCHS = 15
LR = 1e-3
LABELED_FRACTION = 0.20

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ISIC_ROOT = os.path.join(PROJECT_ROOT, "isic2024_fdr")
MODELS_DIR = os.path.join(ISIC_ROOT, "models")
PLOTS_DIR = os.path.join(ISIC_ROOT, "plots")
METRICS_DIR = os.path.join(ISIC_ROOT, "saved_metrics")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(METRICS_DIR, exist_ok=True)

torch.set_float32_matmul_precision('high')
torch.backends.cudnn.benchmark = False

norm_mean = [0.485, 0.456, 0.406]
norm_std = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.RandomRotation(20),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(norm_mean, norm_std),
])

eval_transform = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(norm_mean, norm_std),
])


# =======================
# Dataset
# =======================
class ISIC2024ClsDataset(Dataset):
    def __init__(self, df, transform=None, root=IMG_DIR):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.root = root

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.root, row["image"])
        X = Image.open(img_path)
        if X.mode != "RGB":
            X = X.convert("RGB")
        y = int(row["target"])
        if self.transform is not None:
            X = self.transform(X)
        return X, torch.tensor(y, dtype=torch.long)


class ISIC2024SupervisedDataModule(LightningDataModule):
    """Same splits as Phase 0B, but only the labeled subset is used for training."""
    def __init__(self, batch_size=BATCH_SIZE):
        super().__init__()
        self.batch_size = batch_size
        self.ce_weights = None

    def prepare_data(self):
        df = pd.read_csv(CSV_PATH)
        if "image" not in df.columns:
            df["image"] = df["isic_id"].astype(str) + ".jpg"
        assert "target" in df.columns
        self.df_all = df[["image", "target"]].reset_index(drop=True)

    def setup(self, stage=None):
        # Same splits as Phase 0B (random_state=62 throughout)
        y_all = self.df_all["target"]
        train_df, test_df = train_test_split(
            self.df_all, train_size=0.8, random_state=62, stratify=y_all
        )
        train_final_df, val_df = train_test_split(
            train_df, test_size=0.10, random_state=62, stratify=train_df["target"]
        )

        n_labeled = max(1, int(LABELED_FRACTION * len(train_final_df)))
        idx_all = np.arange(len(train_final_df))
        y_tr = train_final_df["target"].to_numpy()

        sss = StratifiedShuffleSplit(n_splits=1, train_size=n_labeled, random_state=62)
        labeled_idx, _ = next(sss.split(idx_all, y_tr))

        labeled_df = train_final_df.iloc[labeled_idx].reset_index(drop=True)

        self.train_set = ISIC2024ClsDataset(labeled_df, transform=train_transform, root=IMG_DIR)
        self.val_set = ISIC2024ClsDataset(val_df, transform=eval_transform, root=IMG_DIR)
        self.test_set = ISIC2024ClsDataset(test_df, transform=eval_transform, root=IMG_DIR)

        labeled_labels = labeled_df["target"].to_numpy()
        counts = np.bincount(labeled_labels, minlength=NUM_CLASSES).astype(np.float32)
        inv = 1.0 / (counts + 1e-9)
        inv = inv / inv.mean()
        self.ce_weights = torch.tensor(inv, dtype=torch.float32)

        print(f"[ISIC2024-Supervised] Labeled counts: {counts.tolist()} -> CE weights: {inv.tolist()}")
        print(f"[ISIC2024-Supervised] Train(labeled)/Val/Test: {len(labeled_df)}/{len(val_df)}/{len(test_df)}")

    def train_dataloader(self):
        return DataLoader(self.train_set, batch_size=self.batch_size, shuffle=True,
                          pin_memory=True, num_workers=4, persistent_workers=True)

    def val_dataloader(self):
        return DataLoader(self.val_set, batch_size=self.batch_size, shuffle=False,
                          pin_memory=True, num_workers=4, persistent_workers=True)

    def test_dataloader(self):
        return DataLoader(self.test_set, batch_size=self.batch_size, shuffle=False,
                          pin_memory=True, num_workers=4, persistent_workers=True)


# =======================
# Model: supervised-only ResNet18 classifier
# =======================
class ResNet18Classifier(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, pretrained=True):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        b = models.resnet18(weights=weights)
        self.encoder = nn.Sequential(
            b.conv1, b.bn1, b.relu, b.maxpool,
            b.layer1, b.layer2, b.layer3, b.layer4,
        )
        self.cls_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.cls_head(z)


class LitSupervised(LightningModule):
    def __init__(self, lr=LR, ce_weights=None):
        super().__init__()
        self.save_hyperparameters(ignore=["ce_weights"])

        self.net = ResNet18Classifier(num_classes=NUM_CLASSES, pretrained=True)

        if ce_weights is None:
            ce_weights = torch.ones(NUM_CLASSES, dtype=torch.float32)
        elif not isinstance(ce_weights, torch.Tensor):
            ce_weights = torch.tensor(ce_weights, dtype=torch.float32)

        self.register_buffer("class_weights", ce_weights)
        self.ce = nn.CrossEntropyLoss(weight=self.class_weights)

        self.f2_metric = FBetaScore(task="multiclass", num_classes=NUM_CLASSES, beta=2.0, average="macro")

        self.train_loss_hist, self.val_f2_hist, self.val_loss_hist = [], [], []
        self.test_preds, self.test_targets = [], []

    def forward(self, x):
        return self.net(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self.net(x)
        loss = self.ce(logits, y)
        self.log("train/loss", loss, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self.net(x)
        loss = self.ce(logits, y)
        preds_class = logits.argmax(dim=1)
        f2 = self.f2_metric(preds_class, y)
        self.log("val/f2", f2, on_epoch=True, prog_bar=True)
        self.log("val/loss", loss, on_epoch=True, prog_bar=True)
        return {"val_loss": loss.detach(), "val_f2": f2.detach()}

    def on_validation_epoch_end(self):
        val_loss = self.trainer.callback_metrics.get("val/loss")
        val_f2 = self.trainer.callback_metrics.get("val/f2")
        if val_loss is not None: self.val_loss_hist.append(float(val_loss.cpu()))
        if val_f2 is not None: self.val_f2_hist.append(float(val_f2.cpu()))
        train_loss = self.trainer.callback_metrics.get("train/loss")
        if train_loss is not None: self.train_loss_hist.append(float(train_loss.cpu()))

    def test_step(self, batch, batch_idx):
        x, y = batch
        preds = self.forward(x).argmax(dim=1)
        self.test_preds.append(preds.detach().cpu())
        self.test_targets.append(y.detach().cpu())

    def on_test_epoch_end(self):
        preds = torch.cat(self.test_preds).numpy()
        targs = torch.cat(self.test_targets).numpy()

        report = classification_report(targs, preds, digits=3, target_names=["benign", "malignant"])
        f2_macro = fbeta_score(targs, preds, beta=2.0, average='macro')
        f2_positive = fbeta_score(targs, preds, beta=2.0, average='binary', pos_label=1)

        seed = self.hparams.get("seed", "?")
        custom_metrics = (
            f"\n--- Custom F2 Metrics ---\n"
            f"Macro F2-score    : {f2_macro:.3f}\n"
            f"Positive Class F2 : {f2_positive:.3f}\n"
            f"Seed              : {seed}\n"
        )
        final_report = report + custom_metrics
        print("\n=== TEST CLASSIFICATION REPORT ===\n", final_report)

        model_name = self.hparams.get("model_name", "unknown")
        with open(os.path.join(METRICS_DIR, f"test_report_{model_name}.txt"), "w", encoding="utf-8") as f:
            f.write(final_report)

        self._test_f2_macro = f2_macro
        self._test_f2_pos = f2_positive
        self._test_report = final_report

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.hparams.lr)
        scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.2, patience=3)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "monitor": "val/f2"},
        }


# =======================
# Plot helper
# =======================
def plot_and_save(history, title, ylabel, path_png):
    plt.figure(figsize=(8, 5))
    plt.plot(history)
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path_png, dpi=160)
    plt.close()


# =======================
# Experiment Runner
# =======================
def run_experiment(seed, dm):
    print(f"\n{'='*60}")
    print(f"ISIC2024 SUPERVISED-ONLY BASELINE    SEED = {seed}")
    print(f"{'='*60}\n")

    seed_everything(seed, workers=True)

    model_name = f"isic_phase0c_supervised_s{seed}"

    model = LitSupervised(lr=LR, ce_weights=getattr(dm, "ce_weights", None))
    model.hparams.model_name = model_name
    model.hparams.seed = seed

    ckpt = ModelCheckpoint(
        dirpath=MODELS_DIR,
        filename=model_name + "-{epoch:02d}-{val_f2:.4f}",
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

    plot_and_save(model.val_f2_hist, f"Val F2 (supervised, seed={seed})", "F2",
                  os.path.join(PLOTS_DIR, f"{model_name}_val_f2.png"))
    plot_and_save(model.train_loss_hist, f"Train Loss (supervised, seed={seed})", "Loss",
                  os.path.join(PLOTS_DIR, f"{model_name}_train_loss.png"))
    plot_and_save(model.val_loss_hist, f"Val Loss (supervised, seed={seed})", "Loss",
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


# =======================
# Main
# =======================
def main():
    assert torch.cuda.is_available(), "CUDA is NOT available. STOPPING."
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    dm = ISIC2024SupervisedDataModule(batch_size=BATCH_SIZE)
    dm.prepare_data()
    dm.setup()

    seeds = [10, 42, 123]

    results_path = os.path.join(METRICS_DIR, "phase0c_supervised_results.csv")
    completed = set()
    all_results = []
    header = "seed,f2_pos,f2_macro,precision,recall\n"

    if os.path.exists(results_path):
        try:
            existing = pd.read_csv(results_path)
            for _, row in existing.iterrows():
                completed.add(int(row['seed']))
                all_results.append({
                    'seed': int(row['seed']),
                    'f2_pos': float(row['f2_pos']),
                    'f2_macro': float(row['f2_macro']),
                    'precision': float(row['precision']),
                    'recall': float(row['recall']),
                })
            print(f"[resume] Found {len(completed)} completed seeds.")
        except Exception as e:
            print(f"[resume] Could not parse CSV ({e}); starting fresh.")
            completed = set()
            all_results = []
            with open(results_path, "w", encoding="utf-8") as f:
                f.write(header)
    else:
        with open(results_path, "w", encoding="utf-8") as f:
            f.write(header)

    for sd in seeds:
        if sd in completed:
            print(f"[skip] seed={sd} already completed")
            continue

        r = run_experiment(sd, dm)
        all_results.append(r)

        with open(results_path, "a", encoding="utf-8") as f:
            f.write(f"{r['seed']},{r['f2_pos']:.4f},{r['f2_macro']:.4f},"
                    f"{r['precision']:.4f},{r['recall']:.4f}\n")

    # Aggregate
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    vals = np.array([r['f2_pos'] for r in all_results])
    mu, sd_, mn, mx = vals.mean(), vals.std(), vals.min(), vals.max()

    if sd_ <= 0.05:
        verdict = "STABLE (std <= 0.05)"
    elif sd_ <= 0.08:
        verdict = "ACCEPTABLE (std <= 0.08)"
    else:
        verdict = "UNSTABLE (std > 0.08)"

    table_lines = []
    table_lines.append("| Seed | F2 (pos) | Macro F2 | Precision | Recall |")
    table_lines.append("|------|----------|----------|-----------|--------|")
    for r in sorted(all_results, key=lambda x: x['seed']):
        table_lines.append(
            f"| {r['seed']:<4} | {r['f2_pos']:.3f}    | {r['f2_macro']:.3f}    | "
            f"{r['precision']:.3f}     | {r['recall']:.3f}  |"
        )

    summary = f"""=== ISIC2024 PHASE 0C: SUPERVISED-ONLY BASELINE ===
Date: {now}
Architecture: ResNet18 classifier ONLY (no decoder, no reconstruction).
Training data: labeled subset only (~128 images), CE loss only.
Seeds: {seeds}
Config: NUM_EPOCHS={NUM_EPOCHS}, LABELED_FRACTION={LABELED_FRACTION}, LR scheduler patience=3

Results:
{chr(10).join(table_lines)}

Mean F2 (pos): {mu:.4f}
Std  F2 (pos): {sd_:.4f}
Min / Max:     {mn:.4f} / {mx:.4f}

Verdict: {verdict}

Purpose: Scientific control. Compare with Phase 0B (SSL-AE) to see if the
reconstruction signal on unlabeled data actually helps classification.
"""
    print(summary)

    with open(os.path.join(METRICS_DIR, "phase0c_supervised_baseline.txt"), "w", encoding="utf-8") as f:
        f.write(summary)

    with open(os.path.join(METRICS_DIR, "MASTER_LOG.txt"), "a", encoding="utf-8") as f:
        f.write(f"[{now}] ISIC Phase 0C (Supervised-only Baseline): mean F2={mu:.4f}+-{sd_:.4f} "
                f"(seeds={seeds}). Verdict: {verdict}\n")

    print(f"\nISIC2024 Phase 0C complete. Verdict: {verdict}")
    return verdict, all_results


if __name__ == "__main__":
    main()
