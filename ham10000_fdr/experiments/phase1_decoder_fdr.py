#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""HAM10000 v2 Phase 1: Decoder-based FDR (both variants).

Architecture identical to ISIC2024 Phase 3 (the proven winner):
- Classifier: nn.Linear(512, 2) from FULL latent z
- FD Regressor (Conv2d-based): reads from decoder d2 feature map (128-ch)
- Decoder: standard, exposes d2 for FD tap

Loss = CE(labeled) + reconstruction(all) + lambda * FD_MSE(all, from d2)

Lambda values: [3.0, 5.0, 8.0, 10.0, 15.0] -- centered on ISIC2024 sweet spot
(λ=5-8) but extended higher because HAM10000 is ~11x larger and may tolerate
stronger regularization.
Seeds: [10, 42, 123, 7, 2024]
Variants: A (standard) and B (leak-free)

Total: 5 lambdas × 5 seeds × 2 variants = 50 runs.
"""

import os, gc, datetime, sys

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
from sklearn.metrics import classification_report, fbeta_score
from torchmetrics import FBetaScore
from PIL import Image

# =======================
# Config
# =======================
DATA_PATH = "F:/datasets/SkinCancer"
IMG_DIR = os.path.join(DATA_PATH, "images")
SPLIT_CSV = {
    "A": os.path.join(DATA_PATH, "ham10000_split_varA.csv"),
    "B": os.path.join(DATA_PATH, "ham10000_split_varB.csv"),
}

IMG_SIZE = (512, 512)
BATCH_SIZE = 16
NUM_CLASSES = 2
NUM_EPOCHS = 10
LR = 1e-3
RC_RATE = 0.1
LAMBDA_VALUES = [3.0, 5.0, 8.0, 10.0, 15.0]
SEEDS = [10, 42, 123, 7, 2024]

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HAM_ROOT = os.path.join(PROJECT_ROOT, "ham10000_fdr")
MODELS_DIR = os.path.join(HAM_ROOT, "models")
PLOTS_DIR = os.path.join(HAM_ROOT, "plots")
METRICS_DIR = os.path.join(HAM_ROOT, "saved_metrics")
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
# Datasets (with fd_norm)
# =======================
class HAMClsDataset(Dataset):
    """Returns (x, y, fd_norm)."""
    def __init__(self, df, transform=None, root=IMG_DIR):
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
    """Pairs labeled (with oversampling) and unlabeled. Returns (x_l, y_l, fd_l, x_u, fd_u)."""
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


class HAMDataModule(LightningDataModule):
    def __init__(self, variant: str, batch_size=BATCH_SIZE):
        super().__init__()
        assert variant in ("A", "B")
        self.variant = variant
        self.batch_size = batch_size
        self.ce_weights = None

    def prepare_data(self):
        df = pd.read_csv(SPLIT_CSV[self.variant])
        assert {"split", "role", "label_idx", "filename", "fd_norm"}.issubset(df.columns)
        self.df_all = df

    def setup(self, stage=None):
        df = self.df_all
        labeled_df = df[(df["split"] == "train") & (df["role"] == "labeled")].reset_index(drop=True)
        unlabeled_df = df[(df["split"] == "train") & (df["role"] == "unlabeled")].reset_index(drop=True)
        val_df = df[df["split"] == "val"].reset_index(drop=True)
        test_df = df[df["split"] == "test"].reset_index(drop=True)

        self.labeled_set = HAMClsDataset(labeled_df, transform=train_transform, root=IMG_DIR)
        self.unlabeled_set = HAMClsDataset(unlabeled_df, transform=train_transform, root=IMG_DIR)
        self.val_set = HAMClsDataset(val_df, transform=eval_transform, root=IMG_DIR)
        self.test_set = HAMClsDataset(test_df, transform=eval_transform, root=IMG_DIR)

        labeled_labels = labeled_df["label_idx"].to_numpy()
        self.semi_train = SemiSupervisedDataset(
            self.labeled_set, self.unlabeled_set, labeled_labels=labeled_labels, p_min=0.5
        )

        counts = np.bincount(labeled_labels, minlength=NUM_CLASSES).astype(np.float32)
        inv = 1.0 / (counts + 1e-9)
        inv = inv / inv.mean()
        self.ce_weights = torch.tensor(inv, dtype=torch.float32)

        print(f"[HAM-{self.variant}-FDR] Labeled counts: {counts.tolist()} -> CE weights: {inv.tolist()}")
        print(f"[HAM-{self.variant}-FDR] Sizes: labeled={len(labeled_df)}, "
              f"unlabeled={len(unlabeled_df)}, val={len(val_df)}, test={len(test_df)}")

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
# Model: SSL-AE + decoder-based FDR
# =======================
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


class FDRegressorConv(nn.Module):
    """Conv2d-based FD regressor on decoder d2 (128 channels). Same as ISIC2024 Phase 3."""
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


class ResNet18AE_DecoderFD(nn.Module):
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

        self.fd_head = FDRegressorConv(in_channels=128)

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
        d2 = self.dec3(d3)  # 128 channels -- FD tap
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


class LitFractalAE(LightningModule):
    def __init__(self, lambda_fd=1.0, rc_rate=RC_RATE, lr=LR, ce_weights=None):
        super().__init__()
        self.save_hyperparameters(ignore=["ce_weights"])

        self.net = ResNet18AE_DecoderFD(num_classes=NUM_CLASSES, pretrained=True)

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
        fd_all = torch.cat([fd_l, fd_u], dim=0)

        z_all, (o1, o2, o3) = self.net.encode(x_all)
        xrec_all, (d1, d2, d3), d_features = self.net.decode(z_all)

        loss_rec = self.reconstruction_loss(xrec_all, x_all, o1, d1, o2, d2, o3, d3)
        fd_pred_all = self.net.predict_fd_from_decoder(d_features)
        loss_fd = self.mse(fd_pred_all, fd_all)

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
        x, y, fd = batch

        z, (o1, o2, o3) = self.net.encode(x)
        xrec, (d1, d2, d3), d_features = self.net.decode(z)

        loss_rec = self.reconstruction_loss(xrec, x, o1, d1, o2, d2, o3, d3)
        fd_pred = self.net.predict_fd_from_decoder(d_features)
        loss_fd = self.mse(fd_pred, fd)

        logits = self.net.classify_from_latent(z)
        loss_ce = self.ce(logits, y)

        loss = loss_ce + loss_rec + self.hparams.lambda_fd * loss_fd

        preds_class = logits.argmax(dim=1)
        f2 = self.f2_metric(preds_class, y)

        self.log("val/f2", f2, on_epoch=True, prog_bar=True)
        self.log("val/loss", loss, on_epoch=True, prog_bar=True)
        self.log("val/fd", loss_fd, on_epoch=True)

        return {"val_loss": loss.detach(), "val_f2": f2.detach()}

    def on_validation_epoch_end(self):
        val_loss = self.trainer.callback_metrics.get("val/loss")
        val_f2 = self.trainer.callback_metrics.get("val/f2")
        if val_loss is not None: self.val_loss_hist.append(float(val_loss.cpu()))
        if val_f2 is not None: self.val_f2_hist.append(float(val_f2.cpu()))
        train_loss = self.trainer.callback_metrics.get("train/loss_total")
        if train_loss is not None: self.train_loss_hist.append(float(train_loss.cpu()))

    def test_step(self, batch, batch_idx):
        x, y, _fd = batch
        preds = self.forward(x).argmax(dim=1)
        self.test_preds.append(preds.detach().cpu())
        self.test_targets.append(y.detach().cpu())

    def on_test_epoch_end(self):
        preds = torch.cat(self.test_preds).numpy()
        targs = torch.cat(self.test_targets).numpy()

        report = classification_report(targs, preds, digits=3, target_names=["rest", "melanoma"])
        f2_macro = fbeta_score(targs, preds, beta=2.0, average='macro')
        f2_positive = fbeta_score(targs, preds, beta=2.0, average='binary', pos_label=1)

        seed = self.hparams.get("seed", "?")
        lam = self.hparams.get("lambda_fd", "?")
        variant = self.hparams.get("variant", "?")
        custom_metrics = (
            f"\n--- Custom F2 Metrics ---\n"
            f"Variant           : {variant}\n"
            f"Lambda            : {lam}\n"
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
        scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.2, patience=2)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "monitor": "val/f2"},
        }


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


def run_experiment(variant, lambda_fd, seed, dm):
    print(f"\n{'='*60}")
    print(f"HAM v2 DECODER-FDR    VAR={variant}    LAMBDA={lambda_fd}    SEED={seed}")
    print(f"{'='*60}\n")

    seed_everything(seed, workers=True)

    model_name = f"ham2_phase1_decoder_var{variant}_l{lambda_fd}_s{seed}"

    model = LitFractalAE(
        lambda_fd=lambda_fd, rc_rate=RC_RATE, lr=LR,
        ce_weights=getattr(dm, "ce_weights", None)
    )
    model.hparams.model_name = model_name
    model.hparams.seed = seed
    model.hparams.variant = variant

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

    plot_and_save(model.val_f2_hist, f"Val F2 (HAM2 P1, var={variant}, lam={lambda_fd}, seed={seed})", "F2",
                  os.path.join(PLOTS_DIR, f"{model_name}_val_f2.png"))
    plot_and_save(model.train_loss_hist, f"Train Loss (HAM2 P1, var={variant}, lam={lambda_fd}, seed={seed})", "Loss",
                  os.path.join(PLOTS_DIR, f"{model_name}_train_loss.png"))
    plot_and_save(model.val_loss_hist, f"Val Loss (HAM2 P1, var={variant}, lam={lambda_fd}, seed={seed})", "Loss",
                  os.path.join(PLOTS_DIR, f"{model_name}_val_loss.png"))

    f2_pos = getattr(model, '_test_f2_pos', 0.0)
    f2_macro = getattr(model, '_test_f2_macro', 0.0)
    report = getattr(model, '_test_report', '')

    lines = report.strip().split('\n')
    prec, rec = 0.0, 0.0
    for line in lines:
        if 'melanoma' in line:
            parts = line.split()
            try:
                prec = float(parts[1])
                rec = float(parts[2])
            except (IndexError, ValueError):
                pass
            break

    result = {
        'variant': variant,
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


def aggregate(all_results):
    by_lambda = {}
    for r in all_results:
        by_lambda.setdefault(r['lambda'], []).append(r['f2_pos'])

    summary = []
    for lam in sorted(by_lambda.keys()):
        vals = np.array(by_lambda[lam])
        summary.append({
            'lambda': lam, 'mean': vals.mean(), 'std': vals.std(),
            'min': vals.min(), 'max': vals.max(), 'n': len(vals),
        })
    return summary


def run_for_variant(variant, baseline_mean):
    print(f"\n\n{'#'*60}\n# Phase 1 Decoder FDR -- variant {variant}\n{'#'*60}")

    dm = HAMDataModule(variant=variant, batch_size=BATCH_SIZE)
    dm.prepare_data()
    dm.setup()

    results_path = os.path.join(METRICS_DIR, f"phase1_decoder_fdr_var{variant}_results.csv")
    completed = set()
    all_results = []
    header = "variant,lambda,seed,f2_pos,f2_macro,precision,recall\n"

    if os.path.exists(results_path):
        try:
            existing = pd.read_csv(results_path)
            for _, row in existing.iterrows():
                key = (float(row['lambda']), int(row['seed']))
                completed.add(key)
                all_results.append({
                    'variant': str(row['variant']),
                    'lambda': float(row['lambda']),
                    'seed': int(row['seed']),
                    'f2_pos': float(row['f2_pos']),
                    'f2_macro': float(row['f2_macro']),
                    'precision': float(row['precision']),
                    'recall': float(row['recall']),
                })
            print(f"[resume] var={variant}: {len(completed)} (lambda, seed) pairs done.")
        except Exception as e:
            print(f"[resume] Could not parse CSV ({e}); fresh start.")
            completed = set()
            all_results = []
            with open(results_path, "w", encoding="utf-8") as f:
                f.write(header)
    else:
        with open(results_path, "w", encoding="utf-8") as f:
            f.write(header)

    total = len(LAMBDA_VALUES) * len(SEEDS)
    print(f"\nVariant {variant}: total {total}, done {len(completed)}, remaining {total - len(completed)}")

    for lam in LAMBDA_VALUES:
        for sd in SEEDS:
            if (lam, sd) in completed:
                print(f"[skip] var={variant} lambda={lam} seed={sd}")
                continue

            r = run_experiment(variant, lam, sd, dm)
            all_results.append(r)

            with open(results_path, "a", encoding="utf-8") as f:
                f.write(f"{r['variant']},{r['lambda']},{r['seed']},{r['f2_pos']:.4f},"
                        f"{r['f2_macro']:.4f},{r['precision']:.4f},{r['recall']:.4f}\n")

    # Summary
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    lambda_summary = aggregate(all_results)
    beats_count = sum(1 for s in lambda_summary if s['mean'] > baseline_mean)

    if beats_count >= 3:
        verdict = "SUCCESS (>=3 lambdas beat baseline)"
    elif beats_count >= 1:
        verdict = "PARTIAL (1-2 lambdas beat baseline)"
    else:
        verdict = "FAIL (0 lambdas beat baseline)"

    table_lines = ["| Lambda | Seed | F2 (pos) | Macro F2 | Precision | Recall |",
                   "|--------|------|----------|----------|-----------|--------|"]
    for r in sorted(all_results, key=lambda x: (x['lambda'], x['seed'])):
        table_lines.append(
            f"| {r['lambda']:<6} | {r['seed']:<4} | {r['f2_pos']:.3f}    | "
            f"{r['f2_macro']:.3f}    | {r['precision']:.3f}     | {r['recall']:.3f}  |"
        )

    summary_lines = [f"\nPer-lambda means (vs baseline mean {baseline_mean:.4f}):",
                     "| Lambda | Mean F2 | Std    | Delta   | Beats baseline? |",
                     "|--------|---------|--------|---------|-----------------|"]
    for s in lambda_summary:
        beats = s['mean'] > baseline_mean
        summary_lines.append(
            f"| {s['lambda']:<6} | {s['mean']:.4f}  | {s['std']:.4f} | "
            f"{s['mean']-baseline_mean:+.4f} | {'YES' if beats else 'no':<15} |"
        )

    summary = f"""=== HAM10000 v2 PHASE 1: DECODER FDR (VARIANT {variant}) ===
Date: {now}
Architecture: classifier on full z (512); FD regressor (Conv2d) on decoder d2 (128-ch).
Variant: {variant} ({"standard split with leakage" if variant == "A" else "leak-free GroupShuffleSplit by lesion_id"})
Lambda values: {LAMBDA_VALUES}
Seeds: {SEEDS}
Baseline mean F2 (Phase 0B var{variant}): {baseline_mean:.4f}

Per-run results:
{chr(10).join(table_lines)}
{chr(10).join(summary_lines)}

Lambdas beating baseline: {beats_count} / {len(LAMBDA_VALUES)}
Verdict: {verdict}
"""
    print(summary)

    with open(os.path.join(METRICS_DIR, f"phase1_decoder_fdr_var{variant}_summary.txt"), "w",
              encoding="utf-8") as f:
        f.write(summary)

    with open(os.path.join(METRICS_DIR, "MASTER_LOG.txt"), "a", encoding="utf-8") as f:
        f.write(f"[{now}] HAM2 Phase 1 (Variant {variant}): {beats_count}/{len(LAMBDA_VALUES)} lambdas "
                f"beat baseline ({baseline_mean:.4f}). Verdict: {verdict}\n")

    return verdict, all_results


def read_baseline_mean(variant):
    """Read mean F2(pos) from Phase 0B results CSV for the given variant."""
    path = os.path.join(METRICS_DIR, f"phase0b_baseline_var{variant}_results.csv")
    if not os.path.isfile(path):
        print(f"[WARN] Phase 0B results not found for variant {variant}: {path}. Using fallback 0.0.")
        return 0.0
    df = pd.read_csv(path)
    if len(df) == 0:
        return 0.0
    return float(df["f2_pos"].mean())


def main():
    assert torch.cuda.is_available(), "CUDA is NOT available. STOPPING."
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    args = sys.argv[1:]
    variants = args if args else ["A", "B"]

    for v in variants:
        assert v in ("A", "B")
        baseline_mean = read_baseline_mean(v)
        print(f"\nUsing baseline mean for variant {v}: {baseline_mean:.4f}")
        run_for_variant(v, baseline_mean)

    print("\nHAM2 Phase 1 all variants complete.")


if __name__ == "__main__":
    main()
