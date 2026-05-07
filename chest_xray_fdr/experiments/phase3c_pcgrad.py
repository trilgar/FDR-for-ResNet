#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Phase 3C: PCGrad (Projecting Conflicting Gradients).

Reference: Yu et al., "Gradient Surgery for Multi-Task Learning", NeurIPS 2020.

Before applying gradients, project each task's gradient to remove components
that conflict with other tasks. If grad_FD . grad_CE < 0, project grad_FD
onto the normal plane of grad_CE.

Uses decoder-based FDR architecture (best partial results from Phase 2).
Tests multiple lambda values since PCGrad handles conflict directly.
"""

import os, gc, datetime, copy

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset

from lightning import LightningModule, LightningDataModule, Trainer, seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor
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

seed_everything(10, workers=True)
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
# Model: Decoder-Based FDR (same as Phase 2)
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
# PCGrad utility
# =======================
def pcgrad_project(grads):
    """Project conflicting gradients (PCGrad algorithm).

    For each pair of task gradients, if they conflict (negative cosine similarity),
    project one onto the normal plane of the other.

    Args:
        grads: list of gradient tensors (flattened), one per task

    Returns:
        list of projected gradient tensors
    """
    num_tasks = len(grads)
    projected = [g.clone() for g in grads]

    for i in range(num_tasks):
        for j in range(num_tasks):
            if i == j:
                continue
            dot = torch.dot(projected[i], grads[j])
            if dot < 0:
                # Project: remove the conflicting component
                projected[i] -= dot / (grads[j].norm() ** 2 + 1e-8) * grads[j]

    return projected


# =======================
# Lightning module with PCGrad
# =======================
class LitPCGradAE(LightningModule):
    def __init__(self, rc_rate=RC_RATE, lr=LR, lambda_fd=5.0, ce_weights=None):
        super().__init__()
        self.save_hyperparameters(ignore=["ce_weights"])
        self.automatic_optimization = False  # Manual optimization for PCGrad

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
        self._conflict_count = 0
        self._total_steps = 0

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

    def _get_flat_grads(self, loss):
        """Get flat gradient vector for all shared encoder parameters."""
        self.net.zero_grad()
        loss.backward(retain_graph=True)
        grads = []
        for name, p in self.net.named_parameters():
            if p.grad is not None:
                grads.append(p.grad.detach().clone().flatten())
            else:
                grads.append(torch.zeros(p.numel(), device=p.device))
        return torch.cat(grads)

    def _set_flat_grads(self, flat_grad):
        """Set flat gradient vector back to parameters."""
        offset = 0
        for name, p in self.net.named_parameters():
            numel = p.numel()
            if p.grad is None:
                p.grad = flat_grad[offset:offset + numel].view_as(p)
            else:
                p.grad.data = flat_grad[offset:offset + numel].view_as(p)
            offset += numel

    def training_step(self, batch, batch_idx):
        opt = self.optimizers()

        x_l, y_l, fd_l, x_u, fd_u = batch
        x_all = torch.cat([x_l, x_u], dim=0)
        fd_t_all = torch.cat([fd_l, fd_u], dim=0)

        z_all, (o1, o2, o3) = self.net.encode(x_all)
        xrec_all, (d1, d2, d3), d_features = self.net.decode(z_all)

        B_l = x_l.size(0)
        logits_l = self.net.classify_from_latent(z_all[:B_l])
        loss_ce = self.ce(logits_l, y_l)

        loss_rec = self.reconstruction_loss(xrec_all, x_all, o1, d1, o2, d2, o3, d3)

        fd_p_all = self.net.predict_fd_from_decoder(d_features)
        loss_fd = self.mse(fd_p_all, fd_t_all)

        # Get per-task gradients
        grad_ce = self._get_flat_grads(loss_ce)
        grad_rec = self._get_flat_grads(loss_rec)
        grad_fd = self._get_flat_grads(self.hparams.lambda_fd * loss_fd)

        # Track conflicts
        self._total_steps += 1
        if torch.dot(grad_ce, grad_fd) < 0:
            self._conflict_count += 1

        # PCGrad projection
        projected = pcgrad_project([grad_ce, grad_rec, grad_fd])

        # Sum projected gradients
        final_grad = projected[0] + projected[1] + projected[2]

        # Apply projected gradients
        opt.zero_grad()
        self._set_flat_grads(final_grad)
        opt.step()

        # Logging
        total_loss = loss_ce + loss_rec + self.hparams.lambda_fd * loss_fd
        self.log("train/loss_total", total_loss.detach(), on_epoch=True, prog_bar=True)
        self.log("train/ce", loss_ce.detach(), on_epoch=True)
        self.log("train/rec", loss_rec.detach(), on_epoch=True)
        self.log("train/fd", loss_fd.detach(), on_epoch=True)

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

        if self._total_steps > 0:
            self.log("train/conflict_rate", self._conflict_count / self._total_steps, on_epoch=True)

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

        conflict_rate = self._conflict_count / max(self._total_steps, 1)
        custom_metrics = (
            f"\n--- Custom F2 Metrics ---\n"
            f"Macro F2-score    : {f2_macro:.3f}\n"
            f"Positive Class F2 : {f2_positive:.3f}\n"
            f"CE-FD conflict rate: {conflict_rate:.3f}\n"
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
def run_experiment(lambda_fd, dm):
    print(f"\n{'='*60}")
    print(f"PCGrad DECODER FDR: LAMBDA_FD = {lambda_fd}")
    print(f"{'='*60}\n")

    seed_everything(10, workers=True)

    model_name = f"phase3c_pcgrad_l{lambda_fd}"

    model = LitPCGradAE(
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
        precision="32-true",
        deterministic=True,
    )

    trainer.fit(model, dm)
    trainer.test(model, datamodule=dm, ckpt_path=ckpt.best_model_path if ckpt.best_model_path else "best")

    plot_and_save(model.train_loss_hist, f"Train Loss (PCGrad, lambda={lambda_fd})", "Loss",
                  os.path.join(PLOTS_DIR, f"{model_name}_train_loss.png"))
    plot_and_save(model.val_loss_hist, f"Val Loss (PCGrad, lambda={lambda_fd})", "Loss",
                  os.path.join(PLOTS_DIR, f"{model_name}_val_loss.png"))
    plot_and_save(model.val_f2_hist, f"Val F2 (PCGrad, lambda={lambda_fd})", "F2",
                  os.path.join(PLOTS_DIR, f"{model_name}_val_f2.png"))

    f2_pos = getattr(model, '_test_f2_pos', 0.0)
    f2_macro = getattr(model, '_test_f2_macro', 0.0)
    report = getattr(model, '_test_report', '')
    conflict_rate = model._conflict_count / max(model._total_steps, 1)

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
        'f2_pos': f2_pos,
        'f2_macro': f2_macro,
        'precision': prec,
        'recall': rec,
        'vs_baseline': f2_pos - BASELINE_F2_POS,
        'beats_baseline': f2_pos > BASELINE_F2_POS,
        'conflict_rate': conflict_rate,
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

    # Use lambda values from Phase 2 (best partial) + Phase 3 (best single)
    lambda_values = [1.0, 5.0, 10.0, 20.0, 40.0]
    results = []

    for lfd in lambda_values:
        r = run_experiment(lfd, dm)
        results.append(r)

        if r['f2_pos'] > 0.90:
            print(f"\n!!! BREAKTHROUGH: F2(pos) = {r['f2_pos']:.3f} > 0.90. STOPPING. !!!")
            break

    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    n_beat = sum(1 for r in results if r['beats_baseline'])
    n_total = len(results)

    if n_beat >= 3:
        verdict = "SUCCESS"
        next_step = "Phase 4 (refinement)"
    elif n_beat >= 1:
        verdict = "PARTIAL"
        next_step = "Phase 3D (stop-gradient variants)"
    else:
        verdict = "FAIL"
        next_step = "Phase 3D (stop-gradient variants)"

    best = max(results, key=lambda r: r['f2_pos'])

    table_lines = []
    table_lines.append("| Lambda | F2 (pos) | Macro F2 | Precision | Recall | Conflict% | vs Baseline |")
    table_lines.append("|--------|----------|----------|-----------|--------|-----------|-------------|")
    for r in results:
        marker = " *" if r['beats_baseline'] else ""
        table_lines.append(
            f"| {r['lambda']:<6} | {r['f2_pos']:.3f}    | {r['f2_macro']:.3f}    | "
            f"{r['precision']:.3f}     | {r['recall']:.3f}  | {r['conflict_rate']:.1%}      | "
            f"{r['vs_baseline']:+.3f}{marker}       |"
        )

    summary = f"""=== PHASE 3C: PCGRAD ===
Date: {now}
Architecture: ResNet18 AE, Decoder FDR (d2 128ch), PCGrad gradient projection

Results:
{chr(10).join(table_lines)}

Best lambda: {best['lambda']} (F2 pos = {best['f2_pos']:.3f})
Lambdas beating baseline ({BASELINE_F2_POS}): {n_beat} out of {n_total}
Verdict: {verdict}

Next step: {next_step}
"""
    print(summary)

    with open(os.path.join(METRICS_DIR, "phase3c_pcgrad_summary.txt"), "w", encoding="utf-8") as f:
        f.write(summary)

    with open(os.path.join(METRICS_DIR, "MASTER_LOG.txt"), "a", encoding="utf-8") as f:
        f.write(f"[{now}] Phase 3C (PCGrad): Best F2={best['f2_pos']:.3f}, "
                f"{n_beat}/{n_total} beat baseline. Verdict: {verdict}\n")

    print(f"\nPhase 3C complete. Verdict: {verdict}. Next: {next_step}")
    return verdict, results


if __name__ == "__main__":
    main()
