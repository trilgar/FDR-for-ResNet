#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Phase 3B: Adaptive Lambda via GradNorm.

Instead of fixed lambda, uses GradNorm to automatically balance loss weights.
Reference: Chen et al., "GradNorm: Gradient Normalization for Adaptive Loss
Balancing in Deep Multitask Networks", ICML 2018.

Uses latent-split architecture (448/64) as specified.
GradNorm alpha=1.5, applied on layer4 (last shared encoder layer).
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

GRADNORM_ALPHA = 1.5
GRADNORM_LR = 0.025  # Learning rate for the log-weights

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
# Model: Latent-Split ResNet18 AE (same as Phase 1)
# =======================
class FDRegressor(nn.Module):
    def __init__(self, in_channels=64):
        super().__init__()
        self.model = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(in_channels, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1)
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


class ResNet18AE(nn.Module):
    """Latent split: z[:, :448] -> cls, z[:, 448:] -> FD."""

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
            nn.Linear(448, num_classes)
        )
        self.fd_head = FDRegressor(in_channels=64)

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
        return xrec, (dout1, dout2, dout3)

    def classify_from_latent(self, z):
        return self.cls_head(z[:, :448])

    def predict_fd_from_latent(self, z):
        return self.fd_head(z[:, 448:])

    def get_last_shared_layer(self):
        """Returns the last shared encoder layer for GradNorm."""
        return self.l4


# =======================
# Lightning module with GradNorm
# =======================
class LitGradNormAE(LightningModule):
    """GradNorm: adaptive loss weighting for multi-task learning.

    Three tasks: CE (classification), REC (reconstruction), FD (fractal dimension).
    Learnable log-weights are adjusted each step to balance gradient norms.
    """

    def __init__(self, rc_rate=RC_RATE, lr=LR, alpha=GRADNORM_ALPHA,
                 gradnorm_lr=GRADNORM_LR, ce_weights=None):
        super().__init__()
        self.save_hyperparameters(ignore=["ce_weights"])
        self.automatic_optimization = False  # Manual optimization for GradNorm

        self.net = ResNet18AE(num_classes=NUM_CLASSES, pretrained=True)

        if ce_weights is None:
            ce_weights = torch.ones(NUM_CLASSES, dtype=torch.float32)
        elif not isinstance(ce_weights, torch.Tensor):
            ce_weights = torch.tensor(ce_weights, dtype=torch.float32)

        self.register_buffer("class_weights", ce_weights)
        self.ce = nn.CrossEntropyLoss(weight=self.class_weights)
        self.mse = nn.MSELoss()

        self.f2_metric = FBetaScore(task="multiclass", num_classes=NUM_CLASSES, beta=2.0, average="macro")

        # Learnable log-weights for 3 tasks: [CE, REC, FD]
        # Initialize to log(1)=0 so initial weights are all 1.0
        self.log_weights = nn.Parameter(torch.zeros(3))

        # Track initial losses for relative inverse training rate
        self.register_buffer("initial_losses", torch.zeros(3))
        self._initial_losses_set = False

        # Weight history for plotting
        self.weight_history = {0: [], 1: [], 2: []}  # CE, REC, FD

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

    def _get_grad_norm_detached(self, loss, shared_params):
        """Compute gradient norm of loss w.r.t. shared parameters (no graph)."""
        grads = torch.autograd.grad(loss, shared_params, retain_graph=True,
                                     create_graph=False, allow_unused=True)
        total_norm = 0.0
        for g in grads:
            if g is not None:
                total_norm += g.detach().norm() ** 2
        return total_norm.sqrt()

    def training_step(self, batch, batch_idx):
        opt_main = self.optimizers()

        x_l, y_l, fd_l, x_u, fd_u = batch
        x_all = torch.cat([x_l, x_u], dim=0)
        fd_t_all = torch.cat([fd_l, fd_u], dim=0)

        z_all, (o1, o2, o3) = self.net.encode(x_all)
        xrec_all, (d1, d2, d3) = self.net.decode(z_all)

        # Compute individual losses
        B_l = x_l.size(0)
        logits_l = self.net.classify_from_latent(z_all[:B_l])
        loss_ce = self.ce(logits_l, y_l)

        loss_rec = self.reconstruction_loss(xrec_all, x_all, o1, d1, o2, d2, o3, d3)

        fd_p_all = self.net.predict_fd_from_latent(z_all)
        loss_fd = self.mse(fd_p_all, fd_t_all)

        losses = torch.stack([loss_ce, loss_rec, loss_fd])

        # Store initial losses (first step)
        if not self._initial_losses_set:
            self.initial_losses = losses.detach().clone()
            self._initial_losses_set = True

        # Current weights
        weights = torch.exp(self.log_weights).detach()

        # ---- GradNorm: compute per-task gradient norms (detached) ----
        shared_layer = self.net.get_last_shared_layer()
        shared_params = list(shared_layer.parameters())

        grad_norms = []
        for i in range(3):
            gn = self._get_grad_norm_detached(weights[i] * losses[i], shared_params)
            grad_norms.append(gn)
        grad_norms = torch.stack(grad_norms)

        # Compute relative inverse training rate and targets
        r_i = losses.detach() / (self.initial_losses + 1e-8)
        r_mean = r_i.mean()
        target_grad_norm = grad_norms.mean() * (r_i / (r_mean + 1e-8)) ** self.hparams.alpha

        # ---- Update log_weights directly (no autograd through grad norms) ----
        # G_i = w_i * ||∇L_i||, so ∂G_i/∂w_i = ||∇L_i|| (the unweighted grad norm)
        # GradNorm loss = Σ |G_i - target_i|
        # ∂L_gn/∂w_i = sign(G_i - target_i) * ||∇L_i||
        # For log_weights: ∂L_gn/∂log_w_i = ∂L_gn/∂w_i * w_i
        with torch.no_grad():
            unweighted_grad_norms = grad_norms / (weights + 1e-8)
            diff = grad_norms - target_grad_norm
            grad_log_w = torch.sign(diff) * unweighted_grad_norms * weights
            self.log_weights.data -= self.hparams.gradnorm_lr * grad_log_w

            # Renormalize weights to sum to num_tasks (3)
            w = torch.exp(self.log_weights)
            w = w / w.sum() * 3.0
            self.log_weights.data = torch.log(w + 1e-8)

        gradnorm_loss_val = diff.abs().sum()

        # ---- Update model parameters with weighted loss ----
        weights_updated = torch.exp(self.log_weights).detach()
        weighted_loss = (weights_updated * losses).sum()

        opt_main.zero_grad()
        self.manual_backward(weighted_loss)
        opt_main.step()

        # Logging
        w_final = weights_updated
        self.log("train/loss_total", weighted_loss.detach(), on_epoch=True, prog_bar=True)
        self.log("train/ce", loss_ce.detach(), on_epoch=True)
        self.log("train/rec", loss_rec.detach(), on_epoch=True)
        self.log("train/fd", loss_fd.detach(), on_epoch=True)
        self.log("train/w_ce", w_final[0], on_epoch=True)
        self.log("train/w_rec", w_final[1], on_epoch=True)
        self.log("train/w_fd", w_final[2], on_epoch=True)
        self.log("train/gradnorm_loss", gradnorm_loss_val, on_epoch=True)

    def validation_step(self, batch, batch_idx):
        x, y, fd_t = batch

        z, (o1, o2, o3) = self.net.encode(x)
        xrec, (d1, d2, d3) = self.net.decode(z)

        loss_rec = self.reconstruction_loss(xrec, x, o1, d1, o2, d2, o3, d3)
        fd_p = self.net.predict_fd_from_latent(z)
        loss_fd = self.mse(fd_p, fd_t)

        logits = self.net.classify_from_latent(z)
        loss_ce = self.ce(logits, y)

        weights = torch.exp(self.log_weights).detach()
        loss = (weights * torch.stack([loss_ce, loss_rec, loss_fd])).sum()

        preds_class = logits.argmax(dim=1)
        f2 = self.f2_metric(preds_class, y)

        self.log("val/f2", f2, on_epoch=True, prog_bar=True)
        self.log("val/loss", loss, on_epoch=True, prog_bar=True)
        self.log("val/ce", loss_ce, on_epoch=True)
        self.log("val/rec", loss_rec, on_epoch=True)
        self.log("val/fd", loss_fd, on_epoch=True)

        return {"val_loss": loss.detach(), "val_f2": f2.detach()}

    def on_validation_epoch_end(self):
        val_loss = self.trainer.callback_metrics.get("val/loss")
        val_f2 = self.trainer.callback_metrics.get("val/f2")
        if val_loss is not None: self.val_loss_hist.append(float(val_loss.cpu()))
        if val_f2 is not None: self.val_f2_hist.append(float(val_f2.cpu()))
        train_loss = self.trainer.callback_metrics.get("train/loss_total")
        if train_loss is not None: self.train_loss_hist.append(float(train_loss.cpu()))

        # Record weight history
        w = torch.exp(self.log_weights).detach().cpu()
        for i in range(3):
            self.weight_history[i].append(float(w[i]))

        for name, param in self.net.named_parameters():
            if param.grad is not None and 'l4' in name:
                self.log(f"grad_norm/{name}", param.grad.norm().item(), on_epoch=True)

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
        )

        # Add final learned weights
        w = torch.exp(self.log_weights).detach().cpu()
        weight_info = (
            f"\n--- Learned Weights (GradNorm) ---\n"
            f"w_CE  : {w[0]:.4f}\n"
            f"w_REC : {w[1]:.4f}\n"
            f"w_FD  : {w[2]:.4f}\n"
        )
        final_report = report + custom_metrics + weight_info
        print("\n=== TEST CLASSIFICATION REPORT ===\n", final_report)

        model_name = self.hparams.get("model_name", "unknown")
        with open(os.path.join(METRICS_DIR, f"test_report_{model_name}.txt"), "w", encoding="utf-8") as f:
            f.write(final_report)

        self._test_f2_macro = f2_macro
        self._test_f2_pos = f2_positive
        self._test_report = final_report

    def configure_optimizers(self):
        # Main optimizer (all model params except log_weights)
        model_params = [p for n, p in self.named_parameters() if n != 'log_weights']
        opt_main = torch.optim.AdamW(model_params, lr=self.hparams.lr)
        # log_weights are updated manually in training_step (no optimizer needed)
        return opt_main


# =======================
# Plot helpers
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


def plot_weight_evolution(weight_history, path_png):
    """Plot learned weights over epochs."""
    plt.figure(figsize=(10, 6))
    labels = ['w_CE (classification)', 'w_REC (reconstruction)', 'w_FD (fractal dim)']
    for i, label in enumerate(labels):
        if weight_history[i]:
            plt.plot(weight_history[i], label=label, linewidth=2)
    plt.title("GradNorm: Learned Task Weights Over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Weight")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path_png, dpi=160)
    plt.close()


# =======================
# Main
# =======================
def main():
    assert torch.cuda.is_available(), "CUDA is NOT available. STOPPING."
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    dm = ChestXRayDataModule(batch_size=BATCH_SIZE)
    dm.prepare_data()
    dm.setup()

    seed_everything(10, workers=True)

    model_name = "phase3b_gradnorm"

    model = LitGradNormAE(
        rc_rate=RC_RATE, lr=LR, alpha=GRADNORM_ALPHA,
        gradnorm_lr=GRADNORM_LR,
        ce_weights=getattr(dm, "ce_weights", None)
    )
    model.hparams.model_name = model_name

    ckpt = ModelCheckpoint(
        dirpath=MODELS_DIR,
        filename=model_name + "-{epoch:02d}-{val_f2:.4f}",
        monitor="val/f2", mode="max", save_top_k=1
    )
    lrmon = LearningRateMonitor(logging_interval='epoch')
    logger = CSVLogger(MODELS_DIR, name=f"lightning_logs_{model_name}")

    trainer = Trainer(
        max_epochs=NUM_EPOCHS,
        accelerator="gpu",
        devices=1,
        callbacks=[ckpt, lrmon],
        logger=logger,
        precision="16-mixed",
        deterministic=True,
    )

    trainer.fit(model, dm)
    trainer.test(model, datamodule=dm, ckpt_path=ckpt.best_model_path if ckpt.best_model_path else "best")

    # Save plots
    plot_and_save(model.train_loss_hist, "Train Loss (GradNorm)", "Loss",
                  os.path.join(PLOTS_DIR, f"{model_name}_train_loss.png"))
    plot_and_save(model.val_loss_hist, "Val Loss (GradNorm)", "Loss",
                  os.path.join(PLOTS_DIR, f"{model_name}_val_loss.png"))
    plot_and_save(model.val_f2_hist, "Val F2 (GradNorm)", "F2",
                  os.path.join(PLOTS_DIR, f"{model_name}_val_f2.png"))
    plot_weight_evolution(model.weight_history,
                          os.path.join(PLOTS_DIR, f"{model_name}_weight_evolution.png"))

    f2_pos = getattr(model, '_test_f2_pos', 0.0)
    f2_macro = getattr(model, '_test_f2_macro', 0.0)
    report = getattr(model, '_test_report', '')

    # Final learned weights
    w = torch.exp(model.log_weights).detach().cpu()
    w_info = f"Final weights: w_CE={w[0]:.4f}, w_REC={w[1]:.4f}, w_FD={w[2]:.4f}"

    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

    beats_baseline = f2_pos > BASELINE_F2_POS
    verdict = "SUCCESS" if beats_baseline else "FAIL"
    next_step = "Phase 4 (refinement)" if beats_baseline else "Phase 3C (PCGrad)"

    summary = f"""=== PHASE 3B: GRADNORM ===
Date: {now}
Architecture: ResNet18 AE, Latent Split 448/64, GradNorm adaptive weighting
GradNorm alpha: {GRADNORM_ALPHA}, weight LR: {GRADNORM_LR}

Test Results:
  F2 (positive): {f2_pos:.3f}
  Macro F2:      {f2_macro:.3f}
  vs Baseline:   {f2_pos - BASELINE_F2_POS:+.3f}

{w_info}

Weight evolution saved to: plots/{model_name}_weight_evolution.png

Verdict: {verdict}
Next step: {next_step}
"""
    print(summary)

    with open(os.path.join(METRICS_DIR, "phase3b_gradnorm_summary.txt"), "w", encoding="utf-8") as f:
        f.write(summary)

    with open(os.path.join(METRICS_DIR, "MASTER_LOG.txt"), "a", encoding="utf-8") as f:
        f.write(f"[{now}] Phase 3B (GradNorm): F2={f2_pos:.3f}, "
                f"vs baseline {f2_pos - BASELINE_F2_POS:+.3f}. {w_info}. Verdict: {verdict}\n")

    # Cleanup
    del model, trainer
    gc.collect()
    torch.cuda.empty_cache()

    print(f"\nPhase 3B complete. Verdict: {verdict}. Next: {next_step}")


if __name__ == "__main__":
    main()
