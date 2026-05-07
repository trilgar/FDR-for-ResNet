#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Phase 4: Dense Lambda Sweep + Multi-Seed Validation.

Takes the best approach from prior phases (Phase 2: Decoder-based FDR) and:
  1. Samples lambda densely around the known winners (λ=1, λ=5).
  2. Repeats each lambda with 3 seeds [10, 42, 123] to get mean±std.

Architecture: ResNet18 AE, full 512-ch latent for cls, FD from decoder d2 (128ch).
Sweep: lambda ∈ {0.5, 1, 2, 3, 5, 7} × seeds ∈ {10, 42, 123} = 18 runs.
Success criterion: ≥3 lambdas with mean F2(pos) > 0.863.
"""

import os, gc, datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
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
# Config
# =======================
DATA_PATH = "F:/datasets/Chest X-Ray"
TRAIN_DIR = os.path.join(DATA_PATH, "train")
TEST_DIR = os.path.join(DATA_PATH, "test")
TRAIN_CSV = os.path.join(DATA_PATH, "train_with_fd.csv")
TEST_CSV = os.path.join(DATA_PATH, "test_with_fd.csv")

IMG_SIZE = (512, 512)
BATCH_SIZE = 16
NUM_CLASSES = 2
NUM_EPOCHS = 10
LR = 1e-3
LABELED_FRACTION = 0.05
RC_RATE = 0.1

BASELINE_F2_POS = 0.863

norm_mean = [0.485, 0.456, 0.406]
norm_std = [0.229, 0.224, 0.225]

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
PLOTS_DIR = os.path.join(PROJECT_ROOT, "plots")
METRICS_DIR = os.path.join(PROJECT_ROOT, "saved_metrics")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(METRICS_DIR, exist_ok=True)

torch.set_float32_matmul_precision('high')
torch.backends.cudnn.benchmark = True

_LABEL_MAP = {"positive": 1, "negative": 0}

# =======================
# Transforms
# =======================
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
# Datasets
# =======================
class ChestXRayClsDataset(Dataset):
    def __init__(self, df, transform=None, root=TRAIN_DIR):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.root = root

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.root, row["filename"])
        X = Image.open(img_path)
        if X.mode != "RGB":
            X = X.convert("RGB")
        y = int(row["label_idx"])
        fd = float(row["fd_norm"])
        if self.transform is not None:
            X = self.transform(X)
        return X, torch.tensor(y, dtype=torch.long), torch.tensor(fd, dtype=torch.float32)


class SemiSupervisedDataset(Dataset):
    def __init__(self, labeled_ds, unlabeled_ds, labeled_labels, p_min=0.5):
        self.labeled_ds = labeled_ds
        self.unlabeled_ds = unlabeled_ds
        labeled_labels = np.asarray(labeled_labels)
        self.min_idx = np.where(labeled_labels == 1)[0].astype(np.int64)
        self.maj_idx = np.where(labeled_labels == 0)[0].astype(np.int64)
        self.p_min = float(p_min)

    def __len__(self):
        return len(self.unlabeled_ds)

    def __getitem__(self, idx):
        if (len(self.min_idx) > 0) and (np.random.rand() < self.p_min):
            li = np.random.choice(self.min_idx)
        else:
            li = np.random.choice(self.maj_idx)
        lx, ly, lfd = self.labeled_ds[int(li)]
        ux, _, ufd = self.unlabeled_ds[idx]
        return lx, ly, lfd, ux, ufd


class ChestXRayDataModule(LightningDataModule):
    def __init__(self, batch_size=BATCH_SIZE):
        super().__init__()
        self.batch_size = batch_size
        self.ce_weights = None

    def prepare_data(self):
        tr = pd.read_csv(TRAIN_CSV)
        ts = pd.read_csv(TEST_CSV)
        assert len(tr) > 0
        tr["label_idx"] = tr["label_str"].str.lower().map(_LABEL_MAP).astype(int)
        ts["label_idx"] = ts["label_str"].str.lower().map(_LABEL_MAP).astype(int)
        self.df_train_all = tr[["filename", "label_idx", "fd_norm"]].reset_index(drop=True)
        self.df_test_all = ts[["filename", "label_idx", "fd_norm"]].reset_index(drop=True)

    def setup(self, stage=None):
        train_split = 0.9
        valid_split = 0.025
        valid_split_adj = valid_split / (1 - train_split)

        y_all = self.df_train_all["label_idx"]
        # Data split uses random_state=62 (fixed — identical splits across seeds for fair comparison)
        train_df, val_test_df = train_test_split(
            self.df_train_all, train_size=train_split, random_state=62, stratify=y_all
        )
        val_df, _ = train_test_split(
            val_test_df, train_size=valid_split_adj, random_state=62, stratify=val_test_df["label_idx"]
        )

        self.train_full = ChestXRayClsDataset(train_df, transform=train_transform, root=TRAIN_DIR)
        self.val_set = ChestXRayClsDataset(val_df, transform=eval_transform, root=TRAIN_DIR)
        self.test_set = ChestXRayClsDataset(self.df_test_all, transform=eval_transform, root=TEST_DIR)

        n_labeled = max(1, int(LABELED_FRACTION * len(train_df)))
        idx_all = np.arange(len(train_df))
        y_tr = train_df["label_idx"].to_numpy()

        sss = StratifiedShuffleSplit(n_splits=1, train_size=n_labeled, random_state=62)
        labeled_idx, _ = next(sss.split(idx_all, y_tr))
        unlabeled_idx = np.setdiff1d(idx_all, labeled_idx)

        self.train_labeled = Subset(self.train_full, labeled_idx.tolist())
        self.train_unlabeled = Subset(self.train_full, unlabeled_idx.tolist())
        labeled_labels = y_tr[labeled_idx]

        self.semi_train = SemiSupervisedDataset(
            self.train_labeled, self.train_unlabeled, labeled_labels=labeled_labels, p_min=0.5
        )

        counts = np.bincount(labeled_labels, minlength=NUM_CLASSES).astype(np.float32)
        inv = 1.0 / (counts + 1e-9)
        inv = inv / inv.mean()
        self.ce_weights = torch.tensor(inv, dtype=torch.float32)

        print(f"[ChestXRay] Labeled counts: {counts.tolist()} -> CE weights: {inv.tolist()}")
        print(f"[ChestXRay] Train/Val/Test sizes: {len(train_df)}/{len(val_df)}/{len(self.df_test_all)}")

    def train_dataloader(self):
        return DataLoader(self.semi_train, batch_size=self.batch_size, shuffle=True,
                          pin_memory=True, num_workers=8, persistent_workers=True, prefetch_factor=4)

    def val_dataloader(self):
        return DataLoader(self.val_set, batch_size=self.batch_size, shuffle=False,
                          pin_memory=True, num_workers=4, persistent_workers=True)

    def test_dataloader(self):
        return DataLoader(self.test_set, batch_size=self.batch_size, shuffle=False,
                          pin_memory=True, num_workers=4, persistent_workers=True)


# =======================
# Model (decoder-based FDR, same as Phase 2)
# =======================
class FDRegressor(nn.Module):
    def __init__(self, in_channels=128):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(16, 1)
        )

    def forward(self, feature_map):
        return self.model(feature_map).squeeze(1)


class UpBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(in_ch, out_ch, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class ResNet18AEDecoder(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, pretrained=True):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        b = models.resnet18(weights=weights)

        self.enc_conv1 = b.conv1
        self.enc_bn1 = b.bn1
        self.enc_relu = b.relu
        self.enc_maxp = b.maxpool
        self.l1 = b.layer1
        self.l2 = b.layer2
        self.l3 = b.layer3
        self.l4 = b.layer4

        self.dec4 = UpBlock(512, 256)
        self.dec3 = UpBlock(256, 128)
        self.dec2 = UpBlock(128, 64)
        self.dec1 = UpBlock(64, 32)
        self.dec0 = UpBlock(32, 16)
        self.out = nn.Conv2d(16, 3, 1)

        self.ad3 = nn.Conv2d(256, 256, 1)
        self.ad2 = nn.Conv2d(128, 128, 1)
        self.ad1 = nn.Conv2d(64, 64, 1)

        self.cls_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(512, num_classes)
        )

        self.fd_head = FDRegressor(in_channels=128)

    def encode(self, x):
        x = self.enc_relu(self.enc_bn1(self.enc_conv1(x)))
        x = self.enc_maxp(x)
        o1 = self.l1(x)
        o2 = self.l2(o1)
        o3 = self.l3(o2)
        z = self.l4(o3)
        return z, (o1.detach(), o2.detach(), o3.detach())

    def decode(self, z):
        d3 = self.dec4(z)
        d2 = self.dec3(d3)
        d1 = self.dec2(d2)
        dout3, dout2, dout1 = self.ad3(d3), self.ad2(d2), self.ad1(d1)
        u = self.dec1(d1)
        u = self.dec0(u)
        xrec = torch.sigmoid(self.out(u))
        return xrec, (dout1, dout2, dout3), d2

    def classify_from_latent(self, z):
        return self.cls_head(z)

    def predict_fd_from_decoder(self, d_features):
        return self.fd_head(d_features)


# =======================
# Lightning module (plain decoder FDR, same as Phase 2)
# =======================
class LitDecoderFRAE(LightningModule):
    def __init__(self, rc_rate=RC_RATE, lr=LR, lambda_fd=5.0, ce_weights=None):
        super().__init__()
        self.save_hyperparameters(ignore=["ce_weights"])

        self.net = ResNet18AEDecoder(num_classes=NUM_CLASSES, pretrained=True)

        if ce_weights is None:
            ce_weights = torch.ones(NUM_CLASSES, dtype=torch.float32)
        elif not isinstance(ce_weights, torch.Tensor):
            ce_weights = torch.tensor(ce_weights, dtype=torch.float32)

        self.register_buffer("class_weights", ce_weights)
        self.ce = nn.CrossEntropyLoss(weight=self.class_weights)
        self.mse = nn.MSELoss()

        self.f2_metric = FBetaScore(task="multiclass", num_classes=NUM_CLASSES, beta=2.0, average="macro")

        self.train_loss_hist, self.val_f2_hist, self.val_loss_hist = [], [], []
        self.test_preds, self.test_targets = [], []

    def forward(self, x):
        z, _ = self.net.encode(x)
        return self.net.classify_from_latent(z)

    def reconstruction_loss(self, x_rec, x_in, o1, d1, o2, d2, o3, d3):
        base = self.mse(x_rec, x_in)
        if self.hparams.rc_rate:
            base = base + self.hparams.rc_rate * (
                self.mse(o1, d1) + self.mse(o2, d2) + self.mse(o3, d3)
            )
        return base

    def training_step(self, batch, batch_idx):
        x_l, y_l, fd_l, x_u, fd_u = batch

        x_all = torch.cat([x_l, x_u], dim=0)
        fd_t_all = torch.cat([fd_l, fd_u], dim=0)

        z_all, (o1, o2, o3) = self.net.encode(x_all)
        xrec_all, (d1, d2, d3), d_features = self.net.decode(z_all)

        loss_rec = self.reconstruction_loss(xrec_all, x_all, o1, d1, o2, d2, o3, d3)

        fd_p_all = self.net.predict_fd_from_decoder(d_features)
        loss_fd = self.mse(fd_p_all, fd_t_all)

        B_l = x_l.size(0)
        logits_l = self.net.classify_from_latent(z_all[:B_l])
        loss_ce = self.ce(logits_l, y_l)

        loss = loss_ce + loss_rec + self.hparams.lambda_fd * loss_fd

        self.log("train/loss_total", loss, on_epoch=True, prog_bar=True)
        self.log("train/ce", loss_ce, on_epoch=True)
        self.log("train/rec", loss_rec, on_epoch=True)
        self.log("train/fd", loss_fd, on_epoch=True)

        return loss

    def validation_step(self, batch, batch_idx):
        x, y, fd_t = batch

        z, (o1, o2, o3) = self.net.encode(x)
        xrec, (d1, d2, d3), d_features = self.net.decode(z)

        loss_rec = self.reconstruction_loss(xrec, x, o1, d1, o2, d2, o3, d3)
        fd_p = self.net.predict_fd_from_decoder(d_features)
        loss_fd = self.mse(fd_p, fd_t)

        logits = self.net.classify_from_latent(z)
        loss_ce = self.ce(logits, y)

        loss = loss_ce + loss_rec + self.hparams.lambda_fd * loss_fd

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
        train_loss = self.trainer.callback_metrics.get("train/loss_total")
        if train_loss is not None: self.train_loss_hist.append(float(train_loss.cpu()))

    def test_step(self, batch, batch_idx):
        x, y, _ = batch
        preds = self.forward(x).argmax(dim=1)
        self.test_preds.append(preds.detach().cpu())
        self.test_targets.append(y.detach().cpu())

    def on_test_epoch_end(self):
        preds = torch.cat(self.test_preds).numpy()
        targs = torch.cat(self.test_targets).numpy()

        report = classification_report(targs, preds, digits=3, target_names=["negative", "positive"])
        f2_macro = fbeta_score(targs, preds, beta=2.0, average='macro')
        f2_positive = fbeta_score(targs, preds, beta=2.0, average='binary', pos_label=1)

        custom_metrics = (
            f"\n--- Custom F2 Metrics ---\n"
            f"Macro F2-score    : {f2_macro:.3f}\n"
            f"Positive Class F2 : {f2_positive:.3f}\n"
            f"Lambda            : {self.hparams.lambda_fd}\n"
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
        return torch.optim.AdamW(self.net.parameters(), lr=self.hparams.lr)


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
def run_experiment(lambda_fd, seed, dm):
    print(f"\n{'='*60}")
    print(f"LAMBDA_FD = {lambda_fd}    SEED = {seed}")
    print(f"{'='*60}\n")

    seed_everything(seed, workers=True)

    model_name = f"phase4_dense_l{lambda_fd}_s{seed}"

    model = LitDecoderFRAE(
        rc_rate=RC_RATE, lr=LR, lambda_fd=lambda_fd,
        ce_weights=getattr(dm, "ce_weights", None)
    )
    model.hparams.model_name = model_name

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

    plot_and_save(model.val_f2_hist, f"Val F2 (lambda={lambda_fd}, seed={seed})", "F2",
                  os.path.join(PLOTS_DIR, f"{model_name}_val_f2.png"))

    f2_pos = getattr(model, '_test_f2_pos', 0.0)
    f2_macro = getattr(model, '_test_f2_macro', 0.0)
    report = getattr(model, '_test_report', '')

    lines = report.strip().split('\n')
    prec, rec = 0.0, 0.0
    for line in lines:
        if 'positive' in line:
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
        'vs_baseline': f2_pos - BASELINE_F2_POS,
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

    dm = ChestXRayDataModule(batch_size=BATCH_SIZE)
    dm.prepare_data()
    dm.setup()

    lambda_values = [0.5, 1.0, 2.0, 3.0, 5.0, 7.0]
    seeds = [10, 42, 123]

    # Incremental writes + resume support. On restart, we read the CSV,
    # skip (lambda, seed) pairs that are already completed, and append new rows.
    results_path = os.path.join(METRICS_DIR, "phase4_dense_results.csv")
    completed = set()
    all_results = []
    header = "lambda,seed,f2_pos,f2_macro,precision,recall,vs_baseline\n"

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
                    'vs_baseline': float(row['vs_baseline']),
                })
            print(f"[resume] Found {len(completed)} completed runs in {results_path}")
        except Exception as e:
            print(f"[resume] Could not parse existing CSV ({e}); starting fresh.")
            completed = set()
            all_results = []
            with open(results_path, "w", encoding="utf-8") as f:
                f.write(header)
    else:
        with open(results_path, "w", encoding="utf-8") as f:
            f.write(header)

    for lfd in lambda_values:
        for sd in seeds:
            if (lfd, sd) in completed:
                print(f"[skip] lambda={lfd}, seed={sd} — already completed")
                continue

            r = run_experiment(lfd, sd, dm)
            all_results.append(r)

            with open(results_path, "a", encoding="utf-8") as f:
                f.write(f"{r['lambda']},{r['seed']},{r['f2_pos']:.4f},{r['f2_macro']:.4f},"
                        f"{r['precision']:.4f},{r['recall']:.4f},{r['vs_baseline']:+.4f}\n")

            if r['f2_pos'] > 0.90:
                print(f"\n!!! BREAKTHROUGH: F2(pos) = {r['f2_pos']:.3f} > 0.90 !!!")
                # Continue — breakthrough gets logged but doesn't abort the sweep

    # =======================
    # Aggregate per-lambda statistics
    # =======================
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

    agg = {}
    for r in all_results:
        agg.setdefault(r['lambda'], []).append(r['f2_pos'])

    table_lines = []
    table_lines.append("| Lambda | Mean F2 (pos) | Std   | Min   | Max   | # seeds | Beats baseline? |")
    table_lines.append("|--------|---------------|-------|-------|-------|---------|-----------------|")
    n_lambdas_beat = 0
    for lfd in lambda_values:
        vals = np.array(agg.get(lfd, []))
        if len(vals) == 0:
            continue
        mu, sd_, mn, mx = vals.mean(), vals.std(), vals.min(), vals.max()
        beats = mu > BASELINE_F2_POS
        if beats:
            n_lambdas_beat += 1
        marker = " *" if beats else ""
        table_lines.append(
            f"| {lfd:<6} | {mu:.3f}         | {sd_:.3f} | {mn:.3f} | {mx:.3f} | {len(vals):<7} | {str(beats)}{marker}           |"
        )

    n_total = len(lambda_values)
    if n_lambdas_beat >= 3:
        verdict = "SUCCESS"
    elif n_lambdas_beat >= 1:
        verdict = "PARTIAL"
    else:
        verdict = "FAIL"

    if not agg:
        print("[warn] No completed runs to aggregate. Exiting.")
        return "INCOMPLETE", all_results

    best_lambda = max(agg.keys(), key=lambda k: np.mean(agg[k]))
    best_mean = np.mean(agg[best_lambda])

    summary = f"""=== PHASE 4: DENSE LAMBDA SWEEP + MULTI-SEED ===
Date: {now}
Architecture: ResNet18 AE, Decoder FDR (d2 128ch)
Lambda values: {lambda_values}
Seeds: {seeds}
Runs: {len(all_results)}

Per-lambda aggregate (F2 positive across seeds):
{chr(10).join(table_lines)}

Best lambda: {best_lambda} (mean F2 pos = {best_mean:.3f})
Lambdas with mean F2 > baseline ({BASELINE_F2_POS}): {n_lambdas_beat} out of {n_total}
Verdict: {verdict}

Full per-run results: {results_path}
"""
    print(summary)

    with open(os.path.join(METRICS_DIR, "phase4_dense_summary.txt"), "w", encoding="utf-8") as f:
        f.write(summary)

    with open(os.path.join(METRICS_DIR, "MASTER_LOG.txt"), "a", encoding="utf-8") as f:
        f.write(f"[{now}] Phase 4 (Dense + Multi-Seed): Best mean F2={best_mean:.3f} "
                f"(λ={best_lambda}), {n_lambdas_beat}/{n_total} lambdas beat baseline. "
                f"Verdict: {verdict}\n")

    # Plot mean ± std curve
    try:
        xs = sorted(agg.keys())
        means = [np.mean(agg[k]) for k in xs]
        stds = [np.std(agg[k]) for k in xs]
        plt.figure(figsize=(9, 5))
        plt.errorbar(xs, means, yerr=stds, marker='o', capsize=4, label='F2 (pos) mean ± std')
        plt.axhline(BASELINE_F2_POS, linestyle='--', color='red', label=f'SSL-AE baseline ({BASELINE_F2_POS})')
        plt.xlabel("Lambda (FD weight)")
        plt.ylabel("F2 (positive class)")
        plt.title("Phase 4: Dense Lambda Sweep (Decoder FDR, 3 seeds)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, "phase4_dense_sweep.png"), dpi=160)
        plt.close()
    except Exception as e:
        print(f"[warn] plot error: {e}")

    print(f"\nPhase 4 complete. Verdict: {verdict}")
    return verdict, all_results


if __name__ == "__main__":
    main()
