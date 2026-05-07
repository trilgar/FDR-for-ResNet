#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ISIC2024 Phase 3: Decoder-Based FDR.

Architecture:
- Classifier: nn.Linear(512, 2) from full z (NO split)
- FD Regressor: Conv2d-based, reads from decoder d2 feature map (128-ch)
- Decoder: standard, exposes d2 for FD tap

This is the architecture from ae_with_fr_Chest_RES_NET.py (which produced 0.863
on Chest X-Ray single-seed).

Loss = CE(labeled) + reconstruction(all) + lambda * FD_MSE(all, from d2)

Lambda values: [1.0, 5.0, 10.0, 20.0, 40.0] -- larger than Phase 1/2 because
the decoder path attenuates the FD signal further from the latent.
Seeds: [10, 42, 123, 7, 2024] -- 5 seeds for tighter statistics.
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
# Config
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
RC_RATE = 0.1

LAMBDA_VALUES = [1.0, 5.0, 10.0, 20.0, 40.0]
SEEDS = [10, 42, 123, 7, 2024]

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
# Datasets (same as Phase 1/2, with fd_norm)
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


class ISIC2024DataModule(LightningDataModule):
    def __init__(self, batch_size=BATCH_SIZE):
        super().__init__()
        self.batch_size = batch_size
        self.ce_weights = None

    def prepare_data(self):
        df = pd.read_csv(CSV_PATH)
        if "image" not in df.columns:
            df["image"] = df["isic_id"].astype(str) + ".jpg"
        assert {"target", "fd_norm"}.issubset(df.columns)
        self.df_all = df[["image", "target", "fd_norm"]].reset_index(drop=True)

    def setup(self, stage=None):
        y_all = self.df_all["target"]
        train_df, test_df = train_test_split(
            self.df_all, train_size=0.8, random_state=62, stratify=y_all
        )
        train_final_df, val_df = train_test_split(
            train_df, test_size=0.10, random_state=62, stratify=train_df["target"]
        )

        self.train_full = ISIC2024ClsDataset(train_final_df, transform=train_transform, root=IMG_DIR)
        self.val_set = ISIC2024ClsDataset(val_df, transform=eval_transform, root=IMG_DIR)
        self.test_set = ISIC2024ClsDataset(test_df, transform=eval_transform, root=IMG_DIR)

        n_labeled = max(1, int(LABELED_FRACTION * len(train_final_df)))
        idx_all = np.arange(len(train_final_df))
        y_tr = train_final_df["target"].to_numpy()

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

        print(f"[ISIC2024-FDR-Decoder] Labeled counts: {counts.tolist()} -> CE weights: {inv.tolist()}")
        print(f"[ISIC2024-FDR-Decoder] Train_final/Val/Test: {len(train_final_df)}/{len(val_df)}/{len(test_df)}")
        print(f"[ISIC2024-FDR-Decoder] Labeled/Unlabeled: {len(labeled_idx)}/{len(unlabeled_idx)}")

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
    """Conv2d-based FD regressor, reads from decoder d2 (128 channels).

    Matches the reference implementation in ae_with_fr_Chest_RES_NET.py.
    """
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
    """SSL-AE with FD regressor tapped on decoder d2 layer.

    Classifier reads full 512-ch latent z. FD regressor reads d2 (128-ch).
    """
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

        # FD regressor on decoder d2 (128 channels)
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
        d2 = self.dec3(d3)  # 128 channels -- this is the FD tap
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
# Lightning module
# =======================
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

        # FD regression on ALL samples from decoder d2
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

        report = classification_report(targs, preds, digits=3, target_names=["benign", "malignant"])
        f2_macro = fbeta_score(targs, preds, beta=2.0, average='macro')
        f2_positive = fbeta_score(targs, preds, beta=2.0, average='binary', pos_label=1)

        seed = self.hparams.get("seed", "?")
        lam = self.hparams.get("lambda_fd", "?")
        custom_metrics = (
            f"\n--- Custom F2 Metrics ---\n"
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
def run_experiment(lambda_fd, seed, dm):
    print(f"\n{'='*60}")
    print(f"ISIC2024 DECODER-FDR    LAMBDA = {lambda_fd}    SEED = {seed}")
    print(f"{'='*60}\n")

    seed_everything(seed, workers=True)

    model_name = f"isic_phase3_decoder_l{lambda_fd}_s{seed}"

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

    plot_and_save(model.val_f2_hist, f"Val F2 (FDR decoder, lam={lambda_fd}, seed={seed})", "F2",
                  os.path.join(PLOTS_DIR, f"{model_name}_val_f2.png"))
    plot_and_save(model.train_loss_hist, f"Train Loss (FDR decoder, lam={lambda_fd}, seed={seed})", "Loss",
                  os.path.join(PLOTS_DIR, f"{model_name}_train_loss.png"))
    plot_and_save(model.val_loss_hist, f"Val Loss (FDR decoder, lam={lambda_fd}, seed={seed})", "Loss",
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


# =======================
# Aggregate
# =======================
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


# =======================
# Main
# =======================
def main():
    assert torch.cuda.is_available(), "CUDA is NOT available. STOPPING."
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    dm = ISIC2024DataModule(batch_size=BATCH_SIZE)
    dm.prepare_data()
    dm.setup()

    BASELINE_MEAN = 0.6488  # from Phase 0B

    results_path = os.path.join(METRICS_DIR, "phase3_decoder_fdr_results.csv")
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

    # Aggregate & verdict
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    lambda_summary, beats_count = aggregate(all_results, BASELINE_MEAN)

    if beats_count >= 3:
        verdict = "SUCCESS (>=3 lambdas beat baseline) -> Phase 4"
    elif beats_count >= 1:
        verdict = "PARTIAL (1-2 lambdas beat baseline) -> consider Phase 3B-3D"
    else:
        verdict = "FAIL (0 lambdas beat baseline) -> consider Phase 3B-3D"

    table_lines = []
    table_lines.append("| Lambda | Seed | F2 (pos) | Macro F2 | Precision | Recall |")
    table_lines.append("|--------|------|----------|----------|-----------|--------|")
    for r in sorted(all_results, key=lambda x: (x['lambda'], x['seed'])):
        table_lines.append(
            f"| {r['lambda']:<6} | {r['seed']:<4} | {r['f2_pos']:.3f}    | "
            f"{r['f2_macro']:.3f}    | {r['precision']:.3f}     | {r['recall']:.3f}  |"
        )

    summary_lines = []
    summary_lines.append(f"\nPer-lambda means (vs baseline mean {BASELINE_MEAN:.4f}):")
    summary_lines.append("| Lambda | Mean F2 | Std    | Delta   | Beats baseline? |")
    summary_lines.append("|--------|---------|--------|---------|-----------------|")
    for ls in lambda_summary:
        summary_lines.append(
            f"| {ls['lambda']:<6} | {ls['mean']:.4f}  | {ls['std']:.4f} | "
            f"{ls['delta']:+.4f} | {'YES' if ls['beats'] else 'no':<15} |"
        )

    summary = f"""=== ISIC2024 PHASE 3: DECODER-BASED FDR ===
Date: {now}
Architecture: classifier on full z (512); FD regressor (Conv2d-based) on decoder d2 (128-ch).
Lambda values: {LAMBDA_VALUES}
Seeds: {SEEDS} (5 seeds for tighter statistics)
Baseline mean F2 (Phase 0B): {BASELINE_MEAN:.4f}

Per-run results:
{chr(10).join(table_lines)}
{chr(10).join(summary_lines)}

Lambdas beating baseline: {beats_count} / {len(LAMBDA_VALUES)}
Verdict: {verdict}
"""
    print(summary)

    with open(os.path.join(METRICS_DIR, "phase3_decoder_fdr_summary.txt"), "w", encoding="utf-8") as f:
        f.write(summary)

    with open(os.path.join(METRICS_DIR, "MASTER_LOG.txt"), "a", encoding="utf-8") as f:
        f.write(f"[{now}] ISIC Phase 3 (Decoder-based FDR): {beats_count}/{len(LAMBDA_VALUES)} lambdas beat "
                f"baseline ({BASELINE_MEAN:.4f}). Verdict: {verdict}\n")

    print(f"\nISIC2024 Phase 3 complete. Verdict: {verdict}")
    return verdict, all_results, lambda_summary


if __name__ == "__main__":
    main()
