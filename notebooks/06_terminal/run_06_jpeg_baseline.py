#!/usr/bin/env python3
"""ECE 527 Project 5 - 06: JPEG + channel-coded baseline (terminal version of the Colab notebook).

Usage:  python run_06_jpeg_baseline.py [--project-dir DIR] [--force-retrain]
Writes results to DIR/results/06_jpeg_baseline/ and the classifier to DIR/checkpoints/.
CIFAR-10 is downloaded to DIR/datasets/ on first run (or reused if already there).
Runs on CUDA, Apple-silicon MPS, or CPU.
"""
import argparse, os, sys
sys.stdout.reconfigure(line_buffering=True)   # show progress lines immediately through tee
import matplotlib
matplotlib.use("Agg")
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--project-dir", default=str(Path(__file__).resolve().parent))
ap.add_argument("--force-retrain", action="store_true")
args = ap.parse_args()

PROJECT_DIR = Path(args.project_dir).expanduser().resolve()
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints"
RESULTS_DIR = PROJECT_DIR / "results" / "06_jpeg_baseline"
UNIFIED_CSV = PROJECT_DIR / "results" / "unified_rate_comparison.csv"
if not UNIFIED_CSV.exists():   # fall back to the copy shipped next to this script
    UNIFIED_CSV = Path(__file__).resolve().parent / "unified_rate_comparison.csv"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
print("Project dir:", PROJECT_DIR)
print("Results go to:", RESULTS_DIR)

# ======================================================================
# Notebook code cell 2
# ======================================================================
# Imports, seeds and experiment configuration
import io, json, math, random, time, shutil
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import datasets

SEED = 42
def set_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
set_seed()
device = torch.device("cuda" if torch.cuda.is_available() else
                      "mps" if torch.backends.mps.is_available() else "cpu")

# Shared conventions from the finish plan
SNR_GRID_DB = [-10, -5, 0, 5, 10, 15, 20]       # -10 and -5 dB are outside the semantic model's training range
BUDGETS_CU = [128, 256]                          # complex channel uses = 256 / 512 real semantic symbols
N_REALIZATIONS = 3                               # repeated random draws (fading, random guesses)

# JPEG settings
JPEG_QUALITIES = [5, 10, 20, 30, 50, 75, 90]
JPEG_SUBSAMPLING = 2                             # 4:2:0, the PIL/libjpeg default
SIDE_INFO_BITS = math.ceil(math.log2(len(JPEG_QUALITIES)))   # tells the receiver which quality was used

# MCS menu: (name, bits per symbol, code rate). Spectral efficiency eta = bits * rate per complex channel use.
MCS_MENU = [("BPSK 1/4", 1, 1/4), ("BPSK 1/2", 1, 1/2), ("QPSK 1/2", 2, 1/2), ("QPSK 3/4", 2, 3/4),
            ("16-QAM 1/2", 4, 1/2), ("16-QAM 3/4", 4, 3/4), ("64-QAM 2/3", 6, 2/3),
            ("64-QAM 3/4", 6, 3/4), ("64-QAM 5/6", 6, 5/6)]
MCS_ETA = np.array([b * r for _, b, r in MCS_MENU])
SNR_GAP_DB = 0.0                                 # 0 dB = capacity-achieving codes (upper bound); ~2-3 dB mimics practical LDPC

# Pixel classifier training (same recipe as Notebooks 1 and 5)
LEARNING_RATE, NUM_EPOCHS, BATCH_SIZE = 1e-3, 15, 128
P_JPEG_AUG, Q_AUG_RANGE = 0.5, (5, 95)
CLASSIFIER_PATH = CHECKPOINT_DIR / "pixel_classifier_matched_jpegaug.pth"
FORCE_RETRAIN = args.force_retrain                            # keep False so a saved classifier is reused, not overwritten

config = dict(SEED=SEED, SNR_GRID_DB=SNR_GRID_DB, BUDGETS_CU=BUDGETS_CU, N_REALIZATIONS=N_REALIZATIONS,
              JPEG_QUALITIES=JPEG_QUALITIES, JPEG_SUBSAMPLING=JPEG_SUBSAMPLING, SIDE_INFO_BITS=SIDE_INFO_BITS,
              MCS_MENU=MCS_MENU, SNR_GAP_DB=SNR_GAP_DB, LEARNING_RATE=LEARNING_RATE, NUM_EPOCHS=NUM_EPOCHS,
              BATCH_SIZE=BATCH_SIZE, P_JPEG_AUG=P_JPEG_AUG, Q_AUG_RANGE=Q_AUG_RANGE)
with open(RESULTS_DIR / "config_06.json", "w") as f:
    json.dump(config, f, indent=2)
print("Device:", device)
print("MCS efficiencies (bits/complex use):", MCS_ETA.round(3).tolist())

# ======================================================================
# Notebook code cell 3
# ======================================================================
# Load CIFAR-10 as uint8 arrays and rebuild the seed-42 train/val split
drive_copy = PROJECT_DIR / "datasets" / "cifar-10-batches-py"
DATA_ROOT = PROJECT_DIR / "datasets"   # reuses an existing cifar-10-batches-py here
download = not (DATA_ROOT / "cifar-10-batches-py").exists()

train_full = datasets.CIFAR10(root=DATA_ROOT, train=True, download=download)
test_set = datasets.CIFAR10(root=DATA_ROOT, train=False, download=download)
CLASSES = train_full.classes

train_sub, val_sub = random_split(range(len(train_full)), [45000, 5000],
                                  generator=torch.Generator().manual_seed(SEED))
train_idx, val_idx = np.array(train_sub.indices), np.array(val_sub.indices)

X_train, y_train = train_full.data[train_idx], np.array(train_full.targets)[train_idx]
X_val, y_val = train_full.data[val_idx], np.array(train_full.targets)[val_idx]
X_test, y_test = test_set.data, np.array(test_set.targets)

print("train", X_train.shape, "val", X_val.shape, "test", X_test.shape, X_test.dtype)
assert len(X_train) == 45000 and len(X_val) == 5000 and len(X_test) == 10000
assert len(np.intersect1d(train_idx, val_idx)) == 0

# ======================================================================
# Notebook code cell 4
# ======================================================================
# JPEG round trip with header/payload split
def payload_bits(jpeg_bytes):
    """Bits of entropy-coded data after the SOS segment (EOI excluded)."""
    b = jpeg_bytes
    assert b[:2] == b"\xff\xd8" and b[-2:] == b"\xff\xd9"
    i = 2
    while True:
        assert b[i] == 0xFF, "lost marker sync"
        marker, seg_len = b[i + 1], int.from_bytes(b[i + 2:i + 4], "big")
        if marker == 0xDA:                      # SOS: scan data starts after this segment
            start = i + 2 + seg_len
            break
        i += 2 + seg_len
    return 8 * (len(b) - 2 - start)

def jpeg_roundtrip(img_uint8, quality):
    buf = io.BytesIO()
    Image.fromarray(img_uint8).save(buf, format="JPEG", quality=int(quality),
                                    subsampling=JPEG_SUBSAMPLING, optimize=False)
    data = buf.getvalue()
    decoded = np.array(Image.open(io.BytesIO(data)).convert("RGB"))
    return decoded, payload_bits(data), 8 * len(data)

def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2, axis=(1, 2, 3)) / 255.0 ** 2
    return 10 * np.log10(1.0 / np.maximum(mse, 1e-12))

# Quick check on one test image
dec, pb, tb = jpeg_roundtrip(X_test[0], 50)
print(f"q=50: payload {pb} bits, whole file {tb} bits, header {tb - pb} bits, PSNR {psnr(X_test[:1], dec[None])[0]:.2f} dB")
assert dec.shape == (32, 32, 3) and 0 < pb < tb

# ======================================================================
# Notebook code cell 5
# ======================================================================
# Encode every val/test image at every quality level
def encode_split(X):
    n, nq = len(X), len(JPEG_QUALITIES)
    decoded = np.empty((nq,) + X.shape, dtype=np.uint8)
    pay = np.empty((n, nq), dtype=np.int64)
    tot = np.empty((n, nq), dtype=np.int64)
    t0 = time.time()
    for j, q in enumerate(JPEG_QUALITIES):
        for i in range(n):
            decoded[j, i], pay[i, j], tot[i, j] = jpeg_roundtrip(X[i], q)
    enc_ms = 1000 * (time.time() - t0) / (n * nq)
    return decoded, pay, tot, enc_ms

dec_val, pay_val, tot_val, _ = encode_split(X_val)
dec_test, pay_test, tot_test, codec_ms = encode_split(X_test)
psnr_test = np.stack([psnr(X_test, dec_test[j]) for j in range(len(JPEG_QUALITIES))], axis=1)
print(f"Encode+decode time: {codec_ms:.3f} ms per image (CPU, PIL)")

C10 = math.log2(1 + 10 ** (10 / 10))
rate_table = pd.DataFrame({
    "quality": JPEG_QUALITIES,
    "payload_bits_mean": pay_test.mean(0), "payload_bits_std": pay_test.std(0),
    "payload_bits_p5": np.percentile(pay_test, 5, axis=0), "payload_bits_p50": np.median(pay_test, 0),
    "payload_bits_p95": np.percentile(pay_test, 95, axis=0), "payload_bits_max": pay_test.max(0),
    "header_bits_mean": (tot_test - pay_test).mean(0), "file_bits_mean": tot_test.mean(0),
    "payload_bpp": pay_test.mean(0) / 1024, "psnr_db_mean": psnr_test.mean(0),
    "min_complex_uses_at_10dB_ideal": (pay_test.mean(0) + SIDE_INFO_BITS) / C10,
})
rate_table.to_csv(RESULTS_DIR / "jpeg_rate_table.csv", index=False)
np.savez_compressed(RESULTS_DIR / "jpeg_per_image_bits_test.npz", qualities=JPEG_QUALITIES,
                    payload_bits=pay_test, file_bits=tot_test, psnr_db=psnr_test, labels=y_test)
print(rate_table.round(2).to_string(index=False))
assert (np.diff(pay_test.mean(0)) > 0).all(), "mean payload should grow with quality"

# ======================================================================
# Notebook code cell 6
# ======================================================================
# Same backbone + head as the unified semantic model, without the channel
class SemanticEncoder(nn.Module):
    def __init__(self, latent_dim=512):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(256 * 4 * 4, latent_dim))
    def forward(self, x):
        return self.features(x)

class SemanticClassifier(nn.Module):
    def __init__(self, latent_dim=512, num_classes=10):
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

n_params = sum(p.numel() for p in PixelClassifier().parameters())
print(f"Pixel classifier parameters: {n_params:,}")

# Optional cross-check against the unified checkpoint (team's own file, so weights_only=False is acceptable)
for cand in [CHECKPOINT_DIR / "best_unified_semantic_model.pth", PROJECT_DIR / "results" / "best_unified_semantic_model.pth"]:
    if cand.exists():
        ck = torch.load(cand, map_location="cpu", weights_only=False)
        sd = ck.get("model_state_dict", ck) if isinstance(ck, dict) else ck
        n_unified = sum(v.numel() for k, v in sd.items()
                        if torch.is_tensor(v) and v.is_floating_point() and "running_" not in k)
        print(f"Unified checkpoint ({cand.name}) trainable-tensor count: {n_unified:,}  match={n_unified == n_params}")
        break
else:
    print("Unified checkpoint not found; skipping the cross-check.")

# ======================================================================
# Notebook code cell 7
# ======================================================================
# JPEG-augmented training data (augmentation runs in DataLoader workers)
class JPEGAugDataset(Dataset):
    def __init__(self, X, y, p_jpeg):
        self.X, self.y, self.p = X, y, p_jpeg
    def __len__(self):
        return len(self.X)
    def __getitem__(self, i):
        img = self.X[i]
        if random.random() < self.p:
            img, _, _ = jpeg_roundtrip(img, random.randint(*Q_AUG_RANGE))
        return torch.from_numpy(img).permute(2, 0, 1).float() / 255.0, int(self.y[i])

def to_tensor(X_uint8):
    return torch.from_numpy(X_uint8).permute(0, 3, 1, 2).float() / 255.0

@torch.no_grad()
def predict(model, X_uint8, batch=1000):
    model.eval()
    preds, confs = [], []
    for s in range(0, len(X_uint8), batch):
        prob = F.softmax(model(to_tensor(X_uint8[s:s + batch]).to(device)), dim=1)
        c, p = prob.max(1)
        preds.append(p.cpu()); confs.append(c.cpu())
    return torch.cat(preds).numpy(), torch.cat(confs).numpy()

def val_scores(model):
    accs = {"clean": float((predict(model, X_val)[0] == y_val).mean() * 100)}
    for j, q in enumerate(JPEG_QUALITIES):
        accs[f"q{q}"] = float((predict(model, dec_val[j])[0] == y_val).mean() * 100)
    return accs

model = PixelClassifier().to(device)
if CLASSIFIER_PATH.exists() and not FORCE_RETRAIN:
    ck = torch.load(CLASSIFIER_PATH, map_location=device, weights_only=True)
    model.load_state_dict(ck["model_state_dict"])
    print(f"Loaded existing classifier (epoch {ck['epoch']}, val score {ck['val_score']:.2f}%)")
else:
    set_seed()
    loader = DataLoader(JPEGAugDataset(X_train, y_train, P_JPEG_AUG), batch_size=BATCH_SIZE, shuffle=True,
                        num_workers=0, pin_memory=(device.type == "cuda"),
                        generator=torch.Generator().manual_seed(SEED))
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    NB_COPY = device.type == "cuda"
    history, best = [], -1.0
    for epoch in range(1, NUM_EPOCHS + 1):
        model.train(); t0 = time.time(); loss_sum = correct = seen = 0
        for xb, yb in loader:
            # non_blocking copies are only safe on CUDA; on Apple MPS they can deliver corrupted labels
            xb, yb = xb.to(device, non_blocking=NB_COPY), yb.to(device, non_blocking=NB_COPY)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward(); opt.step()
            loss_sum += loss.item() * len(yb); correct += (logits.argmax(1) == yb).sum().item(); seen += len(yb)
        accs = val_scores(model)
        score = float(np.mean(list(accs.values())))
        history.append({"epoch": epoch, "train_loss": loss_sum / seen, "train_acc": 100 * correct / seen,
                        "val_score_mean": score, **{f"val_acc_{k}": v for k, v in accs.items()}})
        if epoch == 1 and accs["clean"] < 20:
            raise RuntimeError("Validation accuracy is at chance after epoch 1: training is broken, stop and report this.")
        if score > best:
            best = score
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "val_score": score,
                        "val_accs": accs, "config": config}, CLASSIFIER_PATH)
        print(f"Epoch {epoch:02d} | loss {loss_sum/seen:.4f} | train {100*correct/seen:.2f}% | "
              f"val clean {accs['clean']:.2f}% q5 {accs['q5']:.2f}% | mean {score:.2f}% | {time.time()-t0:.0f}s")
    pd.DataFrame(history).to_csv(RESULTS_DIR / "pixel_classifier_history.csv", index=False)
    ck = torch.load(CLASSIFIER_PATH, map_location=device, weights_only=True)
    model.load_state_dict(ck["model_state_dict"])
    print(f"Best epoch {ck['epoch']} with mean val score {ck['val_score']:.2f}%")

# ======================================================================
# Notebook code cell 8
# ======================================================================
# Per-image correctness for clean and each JPEG quality on the 10k test set
pred_clean, conf_clean = predict(model, X_test)
correct_test = np.stack([predict(model, dec_test[j])[0] == y_test for j in range(len(JPEG_QUALITIES))], axis=1)
correct_val = np.stack([predict(model, dec_val[j])[0] == y_val for j in range(len(JPEG_QUALITIES))], axis=1)

acc_by_q = pd.DataFrame({"quality": ["clean"] + JPEG_QUALITIES,
                         "accuracy_pct": [100 * (pred_clean == y_test).mean()] + list(100 * correct_test.mean(0)),
                         "payload_bits_mean": [np.nan] + list(pay_test.mean(0)),
                         "psnr_db_mean": [np.nan] + list(psnr_test.mean(0))})
acc_by_q.to_csv(RESULTS_DIR / "jpeg_accuracy_by_quality.csv", index=False)
np.savez_compressed(RESULTS_DIR / "jpeg_per_image_correct_test.npz", qualities=JPEG_QUALITIES,
                    correct=correct_test, correct_clean=(pred_clean == y_test), labels=y_test)
print(acc_by_q.round(2).to_string(index=False))

# ======================================================================
# Notebook code cell 9
# ======================================================================
# Channel and link-adaptation helpers
def capacity(snr_db, gap_db=SNR_GAP_DB):
    return np.log2(1 + 10 ** ((np.asarray(snr_db, dtype=float) - gap_db) / 10))

def best_mcs(snr_db):
    """Index of the highest-efficiency MCS decodable at this SNR, or None."""
    ok = np.where(MCS_ETA <= capacity(snr_db))[0]
    return int(ok[-1]) if len(ok) else None

def pick_quality(pay, bit_budget):
    """Per image, index of the highest quality that fits in the budget; -1 if none fits."""
    fits = (pay + SIDE_INFO_BITS) <= bit_budget
    last = fits.shape[1] - 1 - np.argmax(fits[:, ::-1], axis=1)
    return np.where(fits.any(axis=1), last, -1)

def outcome(correct, q_idx, delivered, labels, rng):
    """Correctness per image: classifier result if delivered, random guess otherwise."""
    rows = np.arange(len(labels))
    hit = correct[rows, np.clip(q_idx, 0, None)] & delivered
    guess = rng.integers(0, 10, size=len(labels)) == labels
    return np.where(delivered, hit, guess)

def choose_mcs_rayleigh(n_cu, snr_db):
    """MCS maximizing expected validation accuracy under block Rayleigh outage (average-SNR knowledge only)."""
    snr_lin = 10 ** ((snr_db - SNR_GAP_DB) / 10)
    best_m, best_val = None, 0.10
    for m, eta in enumerate(MCS_ETA):
        q_idx = pick_quality(pay_val, n_cu * eta)
        acc_if_ok = np.where(q_idx >= 0, correct_val[np.arange(len(q_idx)), np.clip(q_idx, 0, None)], 0.1).mean()
        p_ok = np.exp(-(2 ** eta - 1) / snr_lin)
        expected = p_ok * acc_if_ok + (1 - p_ok) * 0.10
        if expected > best_val:
            best_m, best_val = m, expected
    return best_m

# Sanity checks
assert best_mcs(-20) is None and best_mcs(30) == len(MCS_MENU) - 1
assert MCS_ETA[best_mcs(10)] <= capacity(10) < MCS_ETA[best_mcs(10) + 1]
for s in SNR_GRID_DB:
    m = best_mcs(s)
    print(f"{s:4d} dB | capacity {capacity(s):.3f} | AWGN MCS: {MCS_MENU[m][0] if m is not None else 'none'}")

# ======================================================================
# Notebook code cell 10
# ======================================================================
# Fixed-budget JPEG baseline on the full 10k test set
rows = []
for channel in ["AWGN", "Rayleigh-block"]:
    for n_cu in BUDGETS_CU:
        for snr in SNR_GRID_DB:
            m = best_mcs(snr) if channel == "AWGN" else choose_mcs_rayleigh(n_cu, snr)
            accs, deliv = [], []
            for r in range(N_REALIZATIONS):
                rng = np.random.default_rng([SEED, r, n_cu, snr + 100, int(channel == "AWGN")])
                if m is None:
                    q_idx = np.full(len(y_test), -1); delivered = np.zeros(len(y_test), bool)
                else:
                    q_idx = pick_quality(pay_test, n_cu * MCS_ETA[m])
                    delivered = q_idx >= 0
                    if channel == "Rayleigh-block":
                        h2 = rng.exponential(1.0, size=len(y_test))         # |h|^2 for h ~ CN(0, 1)
                        inst_cap = np.log2(1 + h2 * 10 ** ((snr - SNR_GAP_DB) / 10))
                        delivered &= inst_cap >= MCS_ETA[m]
                accs.append(100 * outcome(correct_test, q_idx, delivered, y_test, rng).mean())
                deliv.append(100 * delivered.mean())
            fit = q_idx >= 0
            rows.append({"channel": channel, "complex_channel_uses": n_cu, "real_symbol_equiv": 2 * n_cu,
                         "snr_db": snr, "mcs": MCS_MENU[m][0] if m is not None else "none",
                         "eta_bits_per_use": MCS_ETA[m] if m is not None else 0.0,
                         "accuracy_pct": np.mean(accs), "accuracy_std": np.std(accs, ddof=1),
                         "delivered_pct": np.mean(deliv),
                         "fits_budget_pct": 100 * fit.mean(),
                         "mean_quality_if_fit": np.mean(np.array(JPEG_QUALITIES)[q_idx[fit]]) if fit.any() else np.nan})
jpeg_budget = pd.DataFrame(rows)
jpeg_budget[jpeg_budget.channel == "AWGN"].to_csv(RESULTS_DIR / "jpeg_baseline_awgn.csv", index=False)
jpeg_budget[jpeg_budget.channel != "AWGN"].to_csv(RESULTS_DIR / "jpeg_baseline_rayleigh.csv", index=False)
print(jpeg_budget.round(2).to_string(index=False))

# ======================================================================
# Notebook code cell 11
# ======================================================================
# Variable-length JPEG: channel uses needed per quality and SNR (AWGN)
rows = []
for snr in SNR_GRID_DB:
    m = best_mcs(snr)
    for j, q in enumerate(JPEG_QUALITIES):
        if m is None:
            rows.append({"snr_db": snr, "quality": q, "mcs": "none", "mean_complex_uses": np.nan,
                         "p95_complex_uses": np.nan, "accuracy_pct": 10.0})
            continue
        cu = np.ceil((pay_test[:, j] + SIDE_INFO_BITS) / MCS_ETA[m])
        rows.append({"snr_db": snr, "quality": q, "mcs": MCS_MENU[m][0], "mean_complex_uses": cu.mean(),
                     "p95_complex_uses": np.percentile(cu, 95), "accuracy_pct": 100 * correct_test[:, j].mean()})
jpeg_rate_curve = pd.DataFrame(rows)
jpeg_rate_curve.to_csv(RESULTS_DIR / "jpeg_accuracy_vs_channel_uses_awgn.csv", index=False)
print(jpeg_rate_curve[jpeg_rate_curve.snr_db.isin([0, 10])].round(1).to_string(index=False))

# ======================================================================
# Notebook code cell 12
# ======================================================================
# Figure 1: accuracy vs SNR at matched channel uses
sem = pd.read_csv(UNIFIED_CSV) if UNIFIED_CSV.exists() else None
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
for ax, n_cu in zip(axes, BUDGETS_CU):
    for channel, style in [("AWGN", "o-"), ("Rayleigh-block", "s--")]:
        d = jpeg_budget[(jpeg_budget.channel == channel) & (jpeg_budget.complex_channel_uses == n_cu)]
        ax.errorbar(d.snr_db, d.accuracy_pct, yerr=d.accuracy_std, fmt=style, capsize=3,
                    label=f"JPEG + ideal coding, {channel}")
    if sem is not None:
        s = sem[sem.Symbols == 2 * n_cu]
        ax.errorbar(s["SNR (dB)"], s["Accuracy (%)"], yerr=s["Accuracy Std"], fmt="^-", capsize=3,
                    label="Unified semantic (NB5), AWGN")
    ax.axhline(10, color="gray", ls=":", lw=1, label="Random guess")
    ax.set_title(f"{n_cu} complex channel uses per image")
    ax.set_xlabel("Average SNR (dB)"); ax.set_xticks(SNR_GRID_DB); ax.grid(alpha=0.3)
axes[0].set_ylabel("Test accuracy (%)"); axes[0].set_ylim(0, 100)
axes[1].legend(loc="lower right", fontsize=8)
fig.suptitle("CIFAR-10 classification at matched channel uses (10k test images)")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "jpeg_vs_semantic_accuracy_vs_snr.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ======================================================================
# Notebook code cell 13
# ======================================================================
# Figure 2: accuracy vs channel uses at 0 dB and 10 dB
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
for ax, snr in zip(axes, [0, 10]):
    d = jpeg_rate_curve[jpeg_rate_curve.snr_db == snr]
    ax.plot(d.mean_complex_uses, d.accuracy_pct, "o-", label="JPEG + ideal coding (q = 5 ... 90)")
    for _, r in d.iterrows():
        ax.annotate(f"q{int(r.quality)}", (r.mean_complex_uses, r.accuracy_pct), fontsize=7,
                    xytext=(3, -10), textcoords="offset points")
    if sem is not None:
        s = sem[sem["SNR (dB)"] == snr]
        ax.plot(s.Symbols / 2, s["Accuracy (%)"], "^", ms=9, label="Unified semantic (NB5)")
        for _, r in s.iterrows():
            ax.annotate(f"{int(r.Symbols)} real", (r.Symbols / 2, r["Accuracy (%)"]), fontsize=7,
                        xytext=(3, 6), textcoords="offset points")
    ax.set_xscale("log"); ax.xaxis.set_major_formatter(plt.matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Mean complex channel uses per image (log)")
    ax.set_title(f"AWGN, {snr} dB ({d.mcs.iloc[0]})"); ax.grid(alpha=0.3, which="both")
axes[0].set_ylabel("Test accuracy (%)"); axes[0].set_ylim(0, 100); axes[0].legend(loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig(RESULTS_DIR / "jpeg_vs_semantic_accuracy_vs_channel_uses.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ======================================================================
# Notebook code cell 14
# ======================================================================
# Key numbers and file list
print("Clean-image pixel classifier accuracy: %.2f%%" % (100 * (pred_clean == y_test).mean()))
print("JPEG header (not transmitted) mean: %.0f bits; q=5 payload mean: %.0f bits" %
      ((tot_test - pay_test).mean(), pay_test[:, 0].mean()))
print("JPEG codec time: %.3f ms per image (CPU)" % codec_ms)
print("\nMatched-budget accuracy at 10 dB and 0 dB:")
print(jpeg_budget[jpeg_budget.snr_db.isin([0, 10])][["channel", "complex_channel_uses", "snr_db", "mcs",
      "accuracy_pct", "delivered_pct", "mean_quality_if_fit"]].round(2).to_string(index=False))
print("\nFiles in", RESULTS_DIR)
for p in sorted(RESULTS_DIR.iterdir()):
    print("  ", p.name)
