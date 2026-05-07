#!/usr/bin/env python
"""Quick benchmark: torch.compile speedup for ResNet18 AE."""

import time
import torch
import torch.nn as nn
from torchvision import models

torch.set_float32_matmul_precision('high')
torch.backends.cudnn.benchmark = True

class UpBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(in_ch, out_ch, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    def forward(self, x): return self.block(x)

class SimpleAE(nn.Module):
    def __init__(self):
        super().__init__()
        b = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.encoder = nn.Sequential(
            b.conv1, b.bn1, b.relu, b.maxpool,
            b.layer1, b.layer2, b.layer3, b.layer4
        )
        self.decoder = nn.Sequential(
            UpBlock(512, 256), UpBlock(256, 128), UpBlock(128, 64),
            UpBlock(64, 32), UpBlock(32, 16), nn.Conv2d(16, 3, 1)
        )
        self.cls = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(512, 2))

    def forward(self, x):
        z = self.encoder(x)
        xrec = torch.sigmoid(self.decoder(z))
        logits = self.cls(z)
        return xrec, logits

def benchmark(model, x, label, n_warmup=5, n_iter=20):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ce = nn.CrossEntropyLoss()
    mse = nn.MSELoss()
    y = torch.randint(0, 2, (x.shape[0],), device='cuda')

    # Warmup
    for _ in range(n_warmup):
        xrec, logits = model(x)
        loss = mse(xrec, x) + ce(logits, y)
        loss.backward()
        opt.step()
        opt.zero_grad()

    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n_iter):
        xrec, logits = model(x)
        loss = mse(xrec, x) + ce(logits, y)
        loss.backward()
        opt.step()
        opt.zero_grad()
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    print(f"  {label}: {elapsed:.2f}s ({n_iter} iters) = {elapsed/n_iter*1000:.1f} ms/iter = {n_iter*x.shape[0]/elapsed:.1f} img/s")
    return elapsed / n_iter

device = 'cuda'
x = torch.randn(32, 3, 512, 512, device=device)  # batch of 32 (16 labeled + 16 unlabeled)

print("Testing WITHOUT torch.compile...")
model1 = SimpleAE().to(device).train()
with torch.amp.autocast('cuda', dtype=torch.float16):
    t_no_compile = benchmark(model1, x, "No compile")

del model1
torch.cuda.empty_cache()

print("\nTesting WITH torch.compile...")
model2 = SimpleAE().to(device).train()
model2 = torch.compile(model2)
with torch.amp.autocast('cuda', dtype=torch.float16):
    t_compiled = benchmark(model2, x, "Compiled", n_warmup=10)

speedup = t_no_compile / t_compiled
print(f"\nSpeedup: {speedup:.2f}x")
print(f"Per-step: {t_no_compile*1000:.1f}ms -> {t_compiled*1000:.1f}ms")

del model2
torch.cuda.empty_cache()
