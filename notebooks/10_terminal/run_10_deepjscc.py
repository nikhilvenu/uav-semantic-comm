#!/usr/bin/env python3
"""ECE 527 Project 5 - 10: small DeepJSCC baseline (finish-plan item N9).

Usage:  python run_10_deepjscc.py [--project-dir DIR] [--epochs N] [--force-retrain]
Needs DIR/checkpoints/pixel_classifier_matched_jpegaug.pth (from notebook 06) and CIFAR-10 in DIR/datasets/
(downloaded if missing). Trains two DeepJSCC autoencoders (128 and 256 complex channel uses), saves them to
DIR/checkpoints/deepjscc_{128,256}cu.pth (skips training if they exist), and writes DIR/results/10_deepjscc/.
Runs on CUDA, Apple MPS or CPU.
"""
import argparse, sys
sys.stdout.reconfigure(line_buffering=True)
import matplotlib
matplotlib.use("Agg")
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--project-dir", default=str(Path(__file__).resolve().parent))
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--force-retrain", action="store_true")
args = ap.parse_args()
PROJECT_DIR = Path(args.project_dir).expanduser().resolve()
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints"
RESULTS_DIR = PROJECT_DIR / "results" / "10_deepjscc"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
DATA_ROOT = PROJECT_DIR / "datasets"
EPOCHS, FORCE_RETRAIN = args.epochs, args.force_retrain
print("Project dir:", PROJECT_DIR)

# ======================================================================
# Notebook code cell 1
# ======================================================================
# Imports, seeds and configuration
import json, math, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch.utils.data import random_split
from torchvision import datasets

SEED = 42
np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else
                      "mps" if torch.backends.mps.is_available() else "cpu")
NB_COPY = device.type == "cuda"            # non_blocking copies corrupt data on Apple MPS (see notebook 06)

BUDGETS_CU = [128, 256]                    # complex channel uses per image = 256 / 512 real symbols
TRAIN_SNR_DB = (0.0, 20.0)                 # same range the semantic models were trained on
SNR_GRID_DB = [-10, -5, 0, 5, 10, 15, 20]
CHANNELS = ["AWGN", "Rayleigh-block"]      # block fading: one h per 128 complex uses
RECEIVERS = ["ZF", "LMMSE"]
N_REALIZATIONS = 3
BATCH, LR, VAL_SNR_DB = 128, 1e-3, 10.0

config = dict(SEED=SEED, BUDGETS_CU=BUDGETS_CU, TRAIN_SNR_DB=TRAIN_SNR_DB, SNR_GRID_DB=SNR_GRID_DB,
              CHANNELS=CHANNELS, RECEIVERS=RECEIVERS, N_REALIZATIONS=N_REALIZATIONS, EPOCHS=EPOCHS,
              BATCH=BATCH, LR=LR, loss="MSE on pixels (non-generative, task-agnostic)",
              checkpoint_selection=f"best validation PSNR at {VAL_SNR_DB} dB AWGN",
              classifier="notebook 06 pixel classifier (same architecture as the unified model, JPEG-augmented); "
                         "not retrained on DeepJSCC outputs",
              snr_definition="average received SNR per complex symbol, E|h|^2 = 1")
with open(RESULTS_DIR / "config_10.json", "w") as f:
    json.dump(config, f, indent=2)
print("Device:", device)

# ======================================================================
# Notebook code cell 2
# ======================================================================
# CIFAR-10 with the same seed-42 45k/5k split as every other notebook
download = not (DATA_ROOT / "cifar-10-batches-py").exists()
train_full = datasets.CIFAR10(root=DATA_ROOT, train=True, download=download)
test_set = datasets.CIFAR10(root=DATA_ROOT, train=False, download=download)
train_sub, val_sub = random_split(range(len(train_full)), [45000, 5000],
                                  generator=torch.Generator().manual_seed(SEED))
to_t = lambda a: torch.from_numpy(a).permute(0, 3, 1, 2).float() / 255.0
X_train = to_t(train_full.data[np.array(train_sub.indices)])
X_val = to_t(train_full.data[np.array(val_sub.indices)])
X_test, y_test = to_t(test_set.data), torch.tensor(test_set.targets)
print("train", tuple(X_train.shape), "val", tuple(X_val.shape), "test", tuple(X_test.shape))

# ======================================================================
# Notebook code cell 3
# ======================================================================
# Channel: real symbols paired into complex uses; AWGN or block Rayleigh (one h per 128 complex uses);
# receiver equalizes with ZF or LMMSE using perfect CSI (same model as notebooks 07 and 09)
def power_normalize(z):
    return F.normalize(z, p=2, dim=1, eps=1e-12) * math.sqrt(z.shape[1])

def channel(x, snr_db, kind="AWGN", receiver="ZF", gen=None):
    """x: (B, K) unit-power real symbols. snr_db: float or (B,) tensor. Returns equalized (B, K)."""
    B, K = x.shape
    c = torch.complex(x[:, 0::2], x[:, 1::2])
    n_cu = c.shape[1]
    snr = torch.as_tensor(snr_db, dtype=torch.float32, device=x.device).reshape(-1, 1).expand(B, 1)
    sigma = torch.sqrt(1.0 / 10 ** (snr / 10))
    rn = lambda *s: torch.randn(*s, generator=gen, device="cpu").to(x.device) if gen is not None else torch.randn(*s, device=x.device)
    noise = sigma * torch.complex(rn(B, n_cu), rn(B, n_cu))
    if kind == "AWGN":
        h = torch.ones(B, n_cu, dtype=torch.complex64, device=x.device)
    else:
        n_h = math.ceil(n_cu / 128)
        h = torch.complex(rn(B, n_h), rn(B, n_h)) / math.sqrt(2)
        h = h.repeat_interleave(128, dim=1)[:, :n_cu]
    c_hat = (h * c + noise) / h
    if receiver == "LMMSE":
        g = h.abs().pow(2) / sigma.pow(2)
        c_hat = c_hat * g / (1 + g)
    out = torch.empty_like(x)
    out[:, 0::2], out[:, 1::2] = c_hat.real, c_hat.imag
    return out

# Unit test: measured AWGN SNR matches the target
x = power_normalize(torch.randn(4000, 256))
for s in [-10, 0, 10, 20]:
    n = channel(x, s) - x
    meas = 10 * math.log10(x.pow(2).mean().item() / n.pow(2).mean().item())
    assert abs(meas - s) < 0.25, (s, meas)
print("Channel SNR unit test passed")

# ======================================================================
# Notebook code cell 4
# ======================================================================
# Small DeepJSCC autoencoder (Bourtsoulatze et al. 2019 style): conv encoder -> 8x8xC real symbols,
# power normalization, channel, mirrored transposed-conv decoder. C = 4 gives 256 reals (128 complex uses),
# C = 8 gives 512 reals (256 complex uses).
class DeepJSCC(nn.Module):
    def __init__(self, n_cu):
        super().__init__()
        c = 2 * n_cu // 64
        self.enc = nn.Sequential(
            nn.Conv2d(3, 16, 5, 2, 2), nn.PReLU(), nn.Conv2d(16, 32, 5, 2, 2), nn.PReLU(),
            nn.Conv2d(32, 32, 5, 1, 2), nn.PReLU(), nn.Conv2d(32, 32, 5, 1, 2), nn.PReLU(),
            nn.Conv2d(32, c, 5, 1, 2))
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(c, 32, 5, 1, 2), nn.PReLU(), nn.ConvTranspose2d(32, 32, 5, 1, 2), nn.PReLU(),
            nn.ConvTranspose2d(32, 32, 5, 1, 2), nn.PReLU(),
            nn.ConvTranspose2d(32, 16, 5, 2, 2, output_padding=1), nn.PReLU(),
            nn.ConvTranspose2d(16, 3, 5, 2, 2, output_padding=1), nn.Sigmoid())
        self.c = c
    def encode(self, img):
        return power_normalize(self.enc(img).flatten(1))
    def decode(self, r):
        return self.dec(r.view(-1, self.c, 8, 8))

for n in BUDGETS_CU:
    m = DeepJSCC(n)
    z = m.encode(torch.rand(2, 3, 32, 32))
    assert z.shape[1] == 2 * n and m.decode(z).shape == (2, 3, 32, 32)
    print(f"DeepJSCC {n} cu: {sum(p.numel() for p in m.parameters()):,} parameters, {z.shape[1]} real symbols")

def psnr(a, b):
    mse = (a - b).pow(2).flatten(1).mean(1).clamp_min(1e-10)
    return 10 * torch.log10(1.0 / mse)

# ======================================================================
# Notebook code cell 5
# ======================================================================
# Train one model per budget with MSE over AWGN at random SNR in [0, 20] dB; keep the best validation PSNR
@torch.no_grad()
def val_psnr(model):
    model.eval()
    g = torch.Generator().manual_seed(SEED)
    out = []
    for s in range(0, len(X_val), 500):
        xb = X_val[s:s + 500].to(device)
        rec = model.decode(channel(model.encode(xb), VAL_SNR_DB, gen=g))
        out.append(psnr(rec, xb).cpu())
    return torch.cat(out).mean().item()

JSCC, histories = {}, []
for n in BUDGETS_CU:
    path = CHECKPOINT_DIR / f"deepjscc_{n}cu.pth"
    model = DeepJSCC(n).to(device)
    if path.exists() and not FORCE_RETRAIN:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model_state_dict"])
        print(f"Loaded {path.name} (epoch {ck['epoch']}, val PSNR {ck['val_psnr']:.2f} dB)")
        histories += ck["history"]
    else:
        opt = torch.optim.Adam(model.parameters(), lr=LR)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
        g = torch.Generator().manual_seed(SEED + n)
        best, hist = -1.0, []
        for epoch in range(1, EPOCHS + 1):
            model.train(); t0 = time.time(); tot = 0.0
            perm = torch.randperm(len(X_train), generator=g)
            for s in range(0, len(perm), BATCH):
                xb = X_train[perm[s:s + BATCH]]
                if torch.rand(1, generator=g).item() < 0.5:
                    xb = xb.flip(3)                                    # horizontal flip augmentation
                xb = xb.to(device, non_blocking=NB_COPY)
                snr = torch.empty(len(xb)).uniform_(*TRAIN_SNR_DB, generator=g).to(device)
                loss = F.mse_loss(model.decode(channel(model.encode(xb), snr)), xb)
                opt.zero_grad(); loss.backward(); opt.step()
                tot += loss.item() * len(xb)
            sched.step()
            v = val_psnr(model)
            hist.append(dict(budget_cu=n, epoch=epoch, train_mse=tot / len(X_train), val_psnr_10dB=v,
                             seconds=time.time() - t0))
            flag = ""
            if v > best:
                best = v; flag = "  (saved)"
                torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "val_psnr": v,
                            "history": hist, "budget_cu": n}, path)
            print(f"[{n} cu] epoch {epoch:2d}/{EPOCHS}  train MSE {tot / len(X_train):.5f}  "
                  f"val PSNR@10dB {v:.2f} dB  {time.time() - t0:.0f}s{flag}")
            if epoch == 1 and v < 15:
                raise RuntimeError("Validation PSNR is near a blank image after epoch 1: training is broken.")
        ck = torch.load(path, map_location="cpu", weights_only=True)
        ck["history"] = hist; torch.save(ck, path)                       # keep the full history
        model.load_state_dict(ck["model_state_dict"])
        histories += hist
    JSCC[n] = model.eval()
pd.DataFrame(histories).to_csv(RESULTS_DIR / "deepjscc_training_history.csv", index=False)

# ======================================================================
# Notebook code cell 6
# ======================================================================
# Pixel classifier from notebook 06 (read-only) classifies the DeepJSCC reconstructions
class SemanticEncoder(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(256 * 4 * 4, latent_dim))
    def forward(self, x):
        return self.features(x)

class SemanticClassifier(nn.Module):
    def __init__(self, latent_dim, num_classes=10):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(latent_dim, 256), nn.ReLU(), nn.Dropout(0.25),
                                    nn.Linear(256, num_classes))
    def forward(self, x):
        return self.layers(x)

class PixelClassifier(nn.Module):
    def __init__(self, latent_dim=512):
        super().__init__()
        self.encoder = SemanticEncoder(latent_dim)
        self.classifier = SemanticClassifier(latent_dim)
    def forward(self, x):
        return self.classifier(self.encoder(x))

ck = torch.load(CHECKPOINT_DIR / "pixel_classifier_matched_jpegaug.pth", map_location="cpu", weights_only=True)
clf = PixelClassifier(); clf.load_state_dict(ck["model_state_dict"]); clf.to(device).eval()

@torch.no_grad()
def classify(X, batch=1000):
    return torch.cat([clf(X[s:s + batch].to(device)).argmax(1).cpu() for s in range(0, len(X), batch)])

clean_acc = 100 * (classify(X_test) == y_test).float().mean().item()
print(f"Pixel classifier on clean test images: {clean_acc:.2f}% (notebook 06: 77.97%)")
assert abs(clean_acc - 77.97) < 0.5, "pixel classifier does not reproduce notebook 06"

# ======================================================================
# Notebook code cell 7
# ======================================================================
# Evaluate on the full test set: accuracy of the pixel classifier on reconstructions, and PSNR
@torch.no_grad()
def evaluate(n, snr_db, kind, receiver, gen, batch=1000):
    model = JSCC[n]; recs = []
    for s in range(0, len(X_test), batch):
        xb = X_test[s:s + batch].to(device)
        recs.append(model.decode(channel(model.encode(xb), snr_db, kind, receiver, gen)).cpu())
    rec = torch.cat(recs)
    return 100 * (classify(rec) == y_test).float().mean().item(), psnr(rec, X_test).mean().item(), rec

rows, examples = [], {}
for n in BUDGETS_CU:
    for kind in CHANNELS:
        for rx in (RECEIVERS if kind != "AWGN" else ["ZF"]):          # ZF and LMMSE differ only under fading
            for snr in SNR_GRID_DB:
                for rep in range(N_REALIZATIONS):
                    gen = torch.Generator().manual_seed(SEED + 1000 * rep + 10 * (snr + 20) + n)
                    acc, p, rec = evaluate(n, snr, kind, rx, gen)
                    rows.append(dict(budget_cu=n, real_symbols=2 * n, channel=kind, receiver=rx, snr_db=snr,
                                     realization=rep, accuracy=acc, psnr_db=p))
                    if kind == "AWGN" and rep == 0 and snr in (0, 10, 20):
                        examples[(n, snr)] = rec[:8]
            print(f"done: {n} cu, {kind}, {rx}")
raw = pd.DataFrame(rows)
raw.to_csv(RESULTS_DIR / "deepjscc_eval_raw.csv", index=False)
summary = (raw.groupby(["budget_cu", "real_symbols", "channel", "receiver", "snr_db"])
              .agg(accuracy=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
                   psnr_db=("psnr_db", "mean")).reset_index())
summary["pixel_classifier_clean_accuracy"] = clean_acc
summary.to_csv(RESULTS_DIR / "deepjscc_baseline.csv", index=False)
print(summary.round(2).to_string(index=False))

# ======================================================================
# Notebook code cell 8
# ======================================================================
# Comparison with the other systems at matched channel uses (AWGN and block Rayleigh, ZF receiver)
L07 = PROJECT_DIR / "results" / "07_rayleigh_learned" / "learned_channel_eval_all.csv"
J06 = PROJECT_DIR / "results" / "06_jpeg_baseline" / "jpeg_baseline_awgn.csv"
fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
for j, n in enumerate(BUDGETS_CU):
    a = axes[j]
    for kind, ls in [("AWGN", "-"), ("Rayleigh-block", "--")]:
        d = summary[(summary.budget_cu == n) & (summary.channel == kind) & (summary.receiver == "ZF")]
        a.errorbar(d.snr_db, d.accuracy, yerr=d.accuracy_std, ls=ls, marker="o", capsize=3,
                   label=f"DeepJSCC + pixel classifier, {kind}")
    if L07.exists():
        l7 = pd.read_csv(L07)
        for kind, ls in [("AWGN", "-"), ("Rayleigh-block", "--")]:
            d = l7[(l7.system == f"unified_{2 * n}") & (l7.channel == kind)]
            a.plot(d.snr_db, d.accuracy_pct, ls=ls, marker="s", label=f"unified semantic ({2 * n} symbols), {kind}")
    if J06.exists():
        d = pd.read_csv(J06)
        d = d[d.complex_channel_uses == n]
        a.plot(d.snr_db, d.accuracy_pct, marker="^", color="grey", label="JPEG + ideal channel code, AWGN")
    a.axhline(clean_acc, color="k", lw=0.8, ls=":", label="pixel classifier, clean images")
    a.axvspan(-10.5, -0.5, color="grey", alpha=0.08)
    a.set_title(f"{n} complex channel uses per image"); a.set_xlabel("Average SNR (dB)"); a.grid(alpha=0.3)
axes[0].set_ylabel("Accuracy (%)"); axes[0].legend(fontsize=7)
fig.suptitle("DeepJSCC (non-generative autoencoder) vs semantic and JPEG baselines (shaded: below training SNR)")
fig.tight_layout(); fig.savefig(RESULTS_DIR / "deepjscc_vs_baselines.png", dpi=150); plt.close(fig)

fig, axes = plt.subplots(len(examples) + 1, 8, figsize=(12, 1.6 * (len(examples) + 1)))
for k in range(8):
    axes[0, k].imshow(X_test[k].permute(1, 2, 0)); axes[0, k].axis("off")
axes[0, 0].set_title("original", fontsize=8, loc="left")
for i, ((n, snr), rec) in enumerate(sorted(examples.items()), start=1):
    for k in range(8):
        axes[i, k].imshow(rec[k].permute(1, 2, 0).clamp(0, 1)); axes[i, k].axis("off")
    axes[i, 0].set_title(f"{n} cu, {snr} dB AWGN", fontsize=8, loc="left")
fig.tight_layout(); fig.savefig(RESULTS_DIR / "deepjscc_reconstructions.png", dpi=120); plt.close(fig)
print("Files in", RESULTS_DIR)
for p in sorted(RESULTS_DIR.iterdir()):
    print("  ", p.name)
