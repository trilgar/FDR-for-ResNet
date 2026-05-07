#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Phase 0: Verify environment & replicate baseline metrics.

Runs ResNet18 supervised classifier on 5% labeled Chest X-Ray data.
Expected: F2(pos) ≈ 0.663, Macro F2 ≈ 0.788 (within ±0.03).
"""

import os, sys, gc, datetime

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
TRAIN_LIST = os.path.join(DATA_PATH, "train.txt")
TEST_LIST = os.path.join(DATA_PATH, "test.txt")

IMG_SIZE = (512, 512)
BATCH_SIZE = 16
NUM_CLASSES = 2
NUM_EPOCHS = 10
LR = 1e-3
LABELED_FRACTION = 0.05

MODEL_NAME = "resnet18_aug_classifier_512_m005"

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
# Dataset
# =======================
def _read_list_file(list_path: str) -> pd.DataFrame:
    rows = []
    with open(list_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 4:
                continue
            _, fname, label_str, _src = parts
            rows.append({"filename": fname, "label_str": label_str})
    return pd.DataFrame(rows)


_LABEL_MAP = {"positive": 1, "negative": 0}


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
        if self.transform is not None:
            X = self.transform(X)
        return X, torch.tensor(y, dtype=torch.long)


class ChestXRayDataModule(LightningDataModule):
    def __init__(self, batch_size=BATCH_SIZE):
        super().__init__()
        self.batch_size = batch_size
        self.ce_weights = None

    def prepare_data(self):
        tr = _read_list_file(TRAIN_LIST)
        ts = _read_list_file(TEST_LIST)
        assert len(tr) > 0, f"No training entries in {TRAIN_LIST}"
        tr["label_idx"] = tr["label_str"].str.lower().map(_LABEL_MAP).astype(int)
        ts["label_idx"] = ts["label_str"].str.lower().map(_LABEL_MAP).astype(int)
        self.df_train_all = tr[["filename", "label_idx"]].reset_index(drop=True)
        self.df_test_all = ts[["filename", "label_idx"]].reset_index(drop=True)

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

        train_full_dataset = ChestXRayClsDataset(train_df, transform=train_transform, root=TRAIN_DIR)

        n_total_train = len(train_df)
        n_labeled = max(1, int(LABELED_FRACTION * n_total_train))

        idx_all = np.arange(n_total_train)
        y_tr = train_df["label_idx"].to_numpy()
        sss = StratifiedShuffleSplit(n_splits=1, train_size=n_labeled, random_state=62)
        labeled_idx, _ = next(sss.split(idx_all, y_tr))

        self.train_set = Subset(train_full_dataset, labeled_idx.tolist())
        used_labels = y_tr[labeled_idx]
        print(f"[ChestXRay] Using {n_labeled}/{n_total_train} ({LABELED_FRACTION:.1%}) samples for training.")

        self.val_set = ChestXRayClsDataset(val_df, transform=eval_transform, root=TRAIN_DIR)
        self.test_set = ChestXRayClsDataset(self.df_test_all, transform=eval_transform, root=TEST_DIR)

        counts = np.bincount(used_labels, minlength=NUM_CLASSES).astype(np.float32)
        inv = 1.0 / (counts + 1e-9)
        inv = inv / inv.mean()
        self.ce_weights = torch.tensor(inv, dtype=torch.float32)
        print(f"[ChestXRay] Used subset counts: {counts.tolist()} -> CE weights: {inv.tolist()}")
        print(f"[ChestXRay] Train/Val/Test sizes: {len(self.train_set)}/{len(self.val_set)}/{len(self.test_set)}")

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
# Model
# =======================
class ResNet18Classifier(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, pretrained=True):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.resnet18(weights=weights)
        self.encoder = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool,
            backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4
        )
        self.cls_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(backbone.fc.in_features, num_classes)
        )

    def forward(self, x):
        return self.cls_head(self.encoder(x))


class LitClassifier(LightningModule):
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
        logits = self.forward(x)
        loss = self.ce(logits, y)
        self.log("train/loss", loss, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self.forward(x)
        loss = self.ce(logits, y)
        preds = logits.argmax(dim=1)
        f2 = self.f2_metric(preds, y)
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

        report = classification_report(targs, preds, digits=3, target_names=["negative", "positive"])
        f2_macro = fbeta_score(targs, preds, beta=2.0, average='macro')
        f2_positive = fbeta_score(targs, preds, beta=2.0, average='binary', pos_label=1)

        custom_metrics = (
            f"\n--- Custom F2 Metrics ---\n"
            f"Macro F2-score    : {f2_macro:.3f}\n"
            f"Positive Class F2 : {f2_positive:.3f}\n"
        )
        final_report = report + custom_metrics
        print("\n=== TEST CLASSIFICATION REPORT ===\n", final_report)

        # Save test report
        report_path = os.path.join(METRICS_DIR, f"test_report_{MODEL_NAME}.txt")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(final_report)

        # Store metrics for phase summary
        self._test_f2_macro = f2_macro
        self._test_f2_pos = f2_positive
        self._test_report = final_report

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr)
        scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.2, patience=2)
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
# Main
# =======================
def main():
    # Verify CUDA
    assert torch.cuda.is_available(), "CUDA is NOT available. STOPPING."
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"CUDA version: {torch.version.cuda}")

    dm = ChestXRayDataModule(batch_size=BATCH_SIZE)
    dm.prepare_data()
    dm.setup()

    model = LitClassifier(lr=LR, ce_weights=getattr(dm, "ce_weights", None))

    ckpt = ModelCheckpoint(
        dirpath=MODELS_DIR,
        filename=MODEL_NAME + "-{epoch:02d}-{val_f2:.4f}",
        monitor="val/f2", mode="max", save_top_k=1
    )
    lrmon = LearningRateMonitor(logging_interval='step')
    logger = CSVLogger(MODELS_DIR, name=f"lightning_logs_{MODEL_NAME}")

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
    plot_and_save(model.train_loss_hist, "Train Loss", "Loss",
                  os.path.join(PLOTS_DIR, f"{MODEL_NAME}_train_loss.png"))
    plot_and_save(model.val_loss_hist, "Validation Loss", "Loss",
                  os.path.join(PLOTS_DIR, f"{MODEL_NAME}_val_loss.png"))
    plot_and_save(model.val_f2_hist, "Validation F2", "F2",
                  os.path.join(PLOTS_DIR, f"{MODEL_NAME}_val_f2.png"))

    # Phase 0 verification
    f2_macro = getattr(model, '_test_f2_macro', None)
    f2_pos = getattr(model, '_test_f2_pos', None)
    test_report = getattr(model, '_test_report', '')

    expected_f2_pos = 0.663
    expected_f2_macro = 0.788
    tolerance = 0.03

    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

    pos_ok = f2_pos is not None and abs(f2_pos - expected_f2_pos) <= tolerance
    macro_ok = f2_macro is not None and abs(f2_macro - expected_f2_macro) <= tolerance

    if pos_ok and macro_ok:
        verdict = "PASS"
    else:
        verdict = "FAIL"

    summary = f"""=== PHASE 0: BASELINE VERIFICATION ===
Date: {now}
Model: {MODEL_NAME}
Architecture: ResNet18 supervised classifier (5% labeled, no AE)

Environment:
  GPU: {torch.cuda.get_device_name(0)}
  CUDA: {torch.version.cuda}
  PyTorch: {torch.__version__}
  GPU Memory: {round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1)} GB

Test Results:
{test_report}

Verification:
  F2 (positive): {f2_pos:.3f} (expected: {expected_f2_pos:.3f}, tolerance: ±{tolerance})
  Macro F2:      {f2_macro:.3f} (expected: {expected_f2_macro:.3f}, tolerance: ±{tolerance})
  Delta F2 pos:  {f2_pos - expected_f2_pos:+.3f}
  Delta Macro:   {f2_macro - expected_f2_macro:+.3f}

Verdict: {verdict}
"""
    print(summary)

    # Save phase summary
    with open(os.path.join(METRICS_DIR, "phase0_baseline_verification.txt"), "w", encoding="utf-8") as f:
        f.write(summary)

    # Update master log
    with open(os.path.join(METRICS_DIR, "MASTER_LOG.txt"), "a", encoding="utf-8") as f:
        f.write(f"[{now}] Phase 0 (Baseline Verification): F2_pos={f2_pos:.3f}, Macro_F2={f2_macro:.3f}. Verdict: {verdict}\n")

    # Cleanup
    del model, trainer
    gc.collect()
    torch.cuda.empty_cache()

    if verdict == "FAIL":
        print("WARNING: Baseline metrics do not match expected values. Investigate before proceeding.")
        sys.exit(1)

    print("Phase 0 PASSED. Ready to proceed to Phase 1.")


if __name__ == "__main__":
    main()
