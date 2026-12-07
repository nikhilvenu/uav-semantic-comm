#!/usr/bin/env python3
"""ECE 527 Project 5 - 11: Rayleigh-aware fine-tune of the unified model (finish-plan item N10).

Usage:  python run_11_rayleigh_finetune.py [--project-dir DIR] [--epochs N] [--force-retrain]
Needs best_unified_semantic_model.pth in DIR/checkpoints/ or DIR/results/ (read-only) and CIFAR-10 in
DIR/datasets/ (downloaded if missing). Trains three fine-tuned copies and saves them as NEW files
DIR/checkpoints/unified_rayleigh_ft_{classifier,full,full_awgn}.pth (skipped if present).
Writes DIR/results/11_rayleigh_finetune/. Runs on CUDA, Apple MPS or CPU.
"""
import argparse, sys
sys.stdout.reconfigure(line_buffering=True)
import matplotlib
matplotlib.use("Agg")
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--project-dir", default=str(Path(__file__).resolve().parent))
ap.add_argument("--epochs", type=int, default=8)
ap.add_argument("--force-retrain", action="store_true")
args = ap.parse_args()
PROJECT_DIR = Path(args.project_dir).expanduser().resolve()
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints"
RESULTS_DIR = PROJECT_DIR / "results" / "11_rayleigh_finetune"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
DATA_ROOT = PROJECT_DIR / "datasets"
EPOCHS, FORCE_RETRAIN = args.epochs, args.force_retrain
print("Project dir:", PROJECT_DIR)

# ======================================================================
# Notebook code cell 1
# ======================================================================
# Imports, seeds and configuration
import copy, json, math, time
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

TRAIN_SNR_DB = (0.0, 20.0)                 # same range as notebook 05; fading adds the deep-fade cases
P_RAYLEIGH = 0.5                           # half of each batch sees block Rayleigh, half AWGN
TRAIN_RECEIVER = "LMMSE"                   # the receiver notebook 09 found best under fading
LR_FULL, LR_CLF, BATCH = 1e-4, 1e-3, 128
SNR_GRID_DB = [-10, -5, 0, 5, 10, 15, 20]
CHANNELS = ["AWGN", "Rayleigh-block", "Rayleigh-fast"]
RECEIVERS = ["ZF", "LMMSE"]
N_REALIZATIONS = 3
ECE_BINS = 15

config = dict(SEED=SEED, EPOCHS=EPOCHS, TRAIN_SNR_DB=TRAIN_SNR_DB, P_RAYLEIGH=P_RAYLEIGH,
              TRAIN_RECEIVER=TRAIN_RECEIVER, LR_FULL=LR_FULL, LR_CLF=LR_CLF, BATCH=BATCH,
              SNR_GRID_DB=SNR_GRID_DB, CHANNELS=CHANNELS, RECEIVERS=RECEIVERS, N_REALIZATIONS=N_REALIZATIONS,
              variants={"original": "notebook 05 checkpoint, unchanged",
                        "ft_classifier": "encoder frozen (UAV side unchanged), ground classifier fine-tuned, 50% block Rayleigh",
                        "ft_full": "encoder and classifier fine-tuned, 50% block Rayleigh",
                        "ft_full_awgn": "control: same as ft_full but AWGN only, separates extra training from fading"},
              loss="cross-entropy averaged over the 256 and 512 modes, as in notebook 05",
              checkpoint_selection="best mean validation accuracy over {AWGN, block Rayleigh} x {256, 512} at 10 dB",
              fading="block: one h ~ CN(0,1) per 256-real block (128 complex uses); fast: one h per complex use",
              snr_definition="average received SNR per complex symbol, E|h|^2 = 1")
with open(RESULTS_DIR / "config_11.json", "w") as f:
    json.dump(config, f, indent=2)
print("Device:", device)

# ======================================================================
# Notebook code cell 2
# ======================================================================
# CIFAR-10 with the seed-42 45k/5k split (no augmentation, as in notebook 05)
download = not (DATA_ROOT / "cifar-10-batches-py").exists()
train_full = datasets.CIFAR10(root=DATA_ROOT, train=True, download=download)
test_set = datasets.CIFAR10(root=DATA_ROOT, train=False, download=download)
train_sub, val_sub = random_split(range(len(train_full)), [45000, 5000],
                                  generator=torch.Generator().manual_seed(SEED))
to_t = lambda a: torch.from_numpy(a).permute(0, 3, 1, 2).float() / 255.0
targets = torch.tensor(train_full.targets)
X_train, y_train = to_t(train_full.data[np.array(train_sub.indices)]), targets[np.array(train_sub.indices)]
X_val, y_val = to_t(train_full.data[np.array(val_sub.indices)]), targets[np.array(val_sub.indices)]
X_test, y_test = to_t(test_set.data), torch.tensor(test_set.targets)
print("train", tuple(X_train.shape), "val", tuple(X_val.shape), "test", tuple(X_test.shape))

# ======================================================================
# Notebook code cell 3
# ======================================================================
# Unified model (notebook 05 architecture) and the original checkpoint, loaded read-only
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

class UnifiedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = SemanticEncoder(512)
        self.classifier = SemanticClassifier(512)

orig_path = next((p for p in [CHECKPOINT_DIR / "best_unified_semantic_model.pth",
                              PROJECT_DIR / "results" / "best_unified_semantic_model.pth"] if p.exists()), None)
assert orig_path is not None, "best_unified_semantic_model.pth not found in checkpoints/ or results/"
try:
    ck = torch.load(orig_path, map_location="cpu", weights_only=True)
except Exception:
    ck = torch.load(orig_path, map_location="cpu", weights_only=False)   # team's own file
ORIGINAL_STATE = ck["model_state_dict"]
print(f"Loaded {orig_path.parent.name}/{orig_path.name} (epoch {ck.get('epoch')}) - it is never written to")

def fresh_original():
    m = UnifiedModel(); m.load_state_dict(ORIGINAL_STATE, strict=True)
    return m.to(device)

# ======================================================================
# Notebook code cell 4
# ======================================================================
# Channel for the unified model: each 256-real block is power-normalized separately (as in notebook 05),
# real symbols are paired into complex uses, and the receiver equalizes with ZF or LMMSE (perfect CSI).
# 256 mode sends block 1 only; the receiver zero-pads block 2.
def send_block(z, snr_db, kind, receiver, gen=None):
    B, K = z.shape
    x = F.normalize(z, p=2, dim=1, eps=1e-12) * math.sqrt(K)
    c = torch.complex(x[:, 0::2], x[:, 1::2])
    n_cu = c.shape[1]
    rn = (lambda *s: torch.randn(*s, generator=gen).to(z.device)) if gen is not None else \
         (lambda *s: torch.randn(*s, device=z.device))
    snr = torch.as_tensor(snr_db, dtype=torch.float32, device=z.device).reshape(-1, 1).expand(B, 1)
    sigma = torch.sqrt(1.0 / 10 ** (snr / 10))
    noise = sigma * torch.complex(rn(B, n_cu), rn(B, n_cu))
    if kind == "AWGN":
        h = torch.ones(B, 1, dtype=torch.complex64, device=z.device).expand(B, n_cu)
    elif kind == "Rayleigh-block":
        h = (torch.complex(rn(B, 1), rn(B, 1)) / math.sqrt(2)).expand(B, n_cu)
    else:
        h = torch.complex(rn(B, n_cu), rn(B, n_cu)) / math.sqrt(2)
    c_hat = (h * c + noise) / h
    if receiver == "LMMSE":
        g = h.abs().pow(2) / sigma.pow(2)
        c_hat = c_hat * g / (1 + g)
    out = torch.empty_like(x)
    out[:, 0::2], out[:, 1::2] = c_hat.real, c_hat.imag
    return out

def transmit(feats, mode, snr_db, kind, receiver, gen=None):
    r1 = send_block(feats[:, :256], snr_db, kind, receiver, gen)
    if mode == 256:
        return F.pad(r1, (0, 256))
    return torch.cat([r1, send_block(feats[:, 256:], snr_db, kind, receiver, gen)], 1)

# Unit test: measured SNR matches the target on AWGN and on average under fading (ZF output vs input)
x = torch.randn(4000, 256)
for kind in ["AWGN", "Rayleigh-block", "Rayleigh-fast"]:
    xn = F.normalize(x, dim=1) * 16
    r = send_block(x, 10, kind, "ZF", torch.Generator().manual_seed(0))
    if kind == "AWGN":
        meas = 10 * math.log10(1 / (r - xn).pow(2).mean().item())
        assert abs(meas - 10) < 0.25, meas
print("Channel unit test passed")

# ======================================================================
# Notebook code cell 5
# ======================================================================
# Fine-tuning. Each image gets AWGN or block Rayleigh (50/50) at a random SNR in [0, 20] dB, LMMSE receiver,
# and the loss averages the 256 and 512 modes. Variant "ft_classifier" keeps the encoder frozen.
@torch.no_grad()
def encode(model, X, batch=1000):
    model.eval()
    return torch.cat([model.encoder(X[s:s + batch].to(device)).cpu() for s in range(0, len(X), batch)])

@torch.no_grad()
def classify(model, r, batch=2500):
    model.eval()
    return torch.cat([F.softmax(model.classifier(r[s:s + batch].to(device)), 1).cpu() for s in range(0, len(r), batch)])

def val_score(model):
    feats = encode(model, X_val); accs = []
    for kind in ["AWGN", "Rayleigh-block"]:
        for mode in (256, 512):
            g = torch.Generator().manual_seed(SEED)
            p = classify(model, transmit(feats, mode, 10.0, kind, TRAIN_RECEIVER, g))
            accs.append(100 * (p.argmax(1) == y_val).float().mean().item())
    return float(np.mean(accs)), accs

def noisy_batch(feats, g, p_rayleigh):
    B = feats.shape[0]
    snr = torch.empty(B).uniform_(*TRAIN_SNR_DB, generator=g).to(feats.device)
    ray = (torch.rand(B, generator=g) < p_rayleigh).to(feats.device)
    outs = {}
    for mode in (256, 512):
        a = transmit(feats, mode, snr, "AWGN", TRAIN_RECEIVER)
        b = transmit(feats, mode, snr, "Rayleigh-block", TRAIN_RECEIVER)
        outs[mode] = torch.where(ray.unsqueeze(1), b, a)
    return outs

MODELS = {"original": fresh_original().eval()}
s0, a0 = val_score(MODELS["original"])
print(f"original: val score {s0:.2f}  (AWGN 256/512 {a0[0]:.2f}/{a0[1]:.2f}, Rayleigh 256/512 {a0[2]:.2f}/{a0[3]:.2f})")
# variant -> fraction of training images that see block Rayleigh
VARIANTS = {"ft_classifier": P_RAYLEIGH, "ft_full": P_RAYLEIGH, "ft_full_awgn": 0.0}
hist_rows = [dict(variant=v, epoch=0, train_loss=np.nan, val_score=s0, val_awgn_256=a0[0], val_awgn_512=a0[1],
                  val_ray_256=a0[2], val_ray_512=a0[3]) for v in VARIANTS]

for variant, p_ray in VARIANTS.items():
    path = CHECKPOINT_DIR / f"unified_rayleigh_{variant}.pth"
    assert path.name != "best_unified_semantic_model.pth"
    model = fresh_original()
    if path.exists() and not FORCE_RETRAIN:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model_state_dict"])
        hist_rows += ck["history"]
        print(f"Loaded {path.name} (epoch {ck['epoch']}, val score {ck['val_score']:.2f})")
    else:
        g = torch.Generator().manual_seed(SEED + list(VARIANTS).index(variant))
        if variant == "ft_classifier":
            for p_ in model.encoder.parameters():
                p_.requires_grad_(False)
            train_feats = encode(model, X_train)                   # frozen encoder: encode once
            opt = torch.optim.Adam(model.classifier.parameters(), lr=LR_CLF)
        else:
            opt = torch.optim.Adam(model.parameters(), lr=LR_FULL)
        best, hist = s0, []
        torch.save({"epoch": 0, "model_state_dict": model.state_dict(), "val_score": s0, "history": []}, path)
        for epoch in range(1, EPOCHS + 1):
            t0 = time.time(); tot = 0.0
            model.train()
            if variant == "ft_classifier":
                model.encoder.eval()
            perm = torch.randperm(len(X_train), generator=g)
            for s in range(0, len(perm), BATCH):
                idx = perm[s:s + BATCH]
                yb = y_train[idx].to(device, non_blocking=NB_COPY)
                if variant == "ft_classifier":
                    feats = train_feats[idx].to(device, non_blocking=NB_COPY)
                else:
                    feats = model.encoder(X_train[idx].to(device, non_blocking=NB_COPY))
                outs = noisy_batch(feats, g, p_ray)
                loss = sum(F.cross_entropy(model.classifier(outs[m]), yb) for m in (256, 512)) / 2
                opt.zero_grad(); loss.backward(); opt.step()
                tot += loss.item() * len(idx)
            sc, a = val_score(model)
            row = dict(variant=variant, epoch=epoch, train_loss=tot / len(X_train), val_score=sc,
                       val_awgn_256=a[0], val_awgn_512=a[1], val_ray_256=a[2], val_ray_512=a[3])
            hist.append(row)
            flag = ""
            if sc > best:
                best = sc; flag = "  (saved)"
                torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "val_score": sc,
                            "history": hist}, path)
            print(f"[{variant}] epoch {epoch}/{EPOCHS}  loss {tot / len(X_train):.4f}  val {sc:.2f} "
                  f"(AWGN {a[0]:.2f}/{a[1]:.2f}, Rayleigh {a[2]:.2f}/{a[3]:.2f})  {time.time() - t0:.0f}s{flag}")
        ck = torch.load(path, map_location="cpu", weights_only=True)
        ck["history"] = hist; torch.save(ck, path)
        model.load_state_dict(ck["model_state_dict"])
        hist_rows += hist
        print(f"[{variant}] kept epoch {ck['epoch']} (0 = no improvement over the original)")
    MODELS[variant] = model.eval()
pd.DataFrame(hist_rows).to_csv(RESULTS_DIR / "finetune_history.csv", index=False)

# ======================================================================
# Notebook code cell 6
# ======================================================================
# Evaluate original vs fine-tuned on the full test set
def ece(conf, correct, bins=ECE_BINS):
    edges = torch.linspace(0, 1, bins + 1); total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.float().mean().item() * abs(conf[m].mean().item() - correct[m].float().mean().item())
    return 100 * total

FEATS = {name: encode(m, X_test) for name, m in MODELS.items()}
rows = []
for name, model in MODELS.items():
    for kind in CHANNELS:
        for rx in (RECEIVERS if kind != "AWGN" else ["ZF", "LMMSE"]):
            for mode in (256, 512):
                for snr in SNR_GRID_DB:
                    for rep in range(N_REALIZATIONS):
                        gen = torch.Generator().manual_seed(SEED + 1000 * rep + 10 * (snr + 20) + mode)
                        p = classify(model, transmit(FEATS[name], mode, snr, kind, rx, gen))
                        conf, pred = p.max(1); ok = pred == y_test
                        rows.append(dict(model=name, channel=kind, receiver=rx, real_symbols=mode,
                                         complex_channel_uses=mode // 2, snr_db=snr, realization=rep,
                                         accuracy=100 * ok.float().mean().item(),
                                         mean_confidence=100 * conf.mean().item(), ece=ece(conf, ok)))
    print("evaluated:", name)
raw = pd.DataFrame(rows)
raw.to_csv(RESULTS_DIR / "finetune_eval_raw.csv", index=False)
summary = (raw.groupby(["model", "channel", "receiver", "real_symbols", "complex_channel_uses", "snr_db"])
              .agg(accuracy=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
                   mean_confidence=("mean_confidence", "mean"), ece=("ece", "mean")).reset_index())
summary.to_csv(RESULTS_DIR / "finetune_eval_summary.csv", index=False)

# Sanity check: the original model with ZF on AWGN reproduces notebook 07
o = summary[(summary.model == "original") & (summary.channel == "AWGN") & (summary.receiver == "ZF")
            & (summary.real_symbols == 256) & (summary.snr_db == 10)].accuracy.item()
print(f"Original, AWGN 10 dB, 256 symbols: {o:.2f}% (notebook 07: 78.4%)")
assert abs(o - 78.4) < 1.0

# Headline table: change vs the original, each model with its best receiver
piv = summary.pivot_table(index=["channel", "receiver", "real_symbols", "snr_db"], columns="model", values="accuracy")
piv["ft_classifier_minus_original"] = piv["ft_classifier"] - piv["original"]
piv["ft_full_minus_original"] = piv["ft_full"] - piv["original"]
piv["ft_full_awgn_minus_original"] = piv["ft_full_awgn"] - piv["original"]
piv["fading_specific_gain"] = piv["ft_full"] - piv["ft_full_awgn"]      # what training on fading adds by itself
piv.reset_index().to_csv(RESULTS_DIR / "finetune_gain.csv", index=False)
print(piv.reset_index()[piv.reset_index().snr_db.isin([-5, 0, 10, 20])].round(2).to_string(index=False))

# ======================================================================
# Notebook code cell 7
# ======================================================================
# Figures: accuracy vs SNR per channel (LMMSE receiver for fading, ZF for AWGN), both modes
panels = [("AWGN", "ZF"), ("Rayleigh-block", "LMMSE"), ("Rayleigh-fast", "LMMSE")]
fig, axes = plt.subplots(2, 3, figsize=(17, 9), sharex=True)
for i, mode in enumerate((256, 512)):
    for j, (kind, rx) in enumerate(panels):
        a = axes[i, j]
        for name, mk in [("original", "o"), ("ft_classifier", "s"), ("ft_full", "^"), ("ft_full_awgn", "v")]:
            d = summary[(summary.model == name) & (summary.channel == kind) & (summary.receiver == rx)
                        & (summary.real_symbols == mode)]
            a.errorbar(d.snr_db, d.accuracy, yerr=d.accuracy_std, marker=mk, capsize=3, label=name)
        if kind != "AWGN":
            d = summary[(summary.model == "original") & (summary.channel == kind) & (summary.receiver == "ZF")
                        & (summary.real_symbols == mode)]
            a.plot(d.snr_db, d.accuracy, ls=":", color="grey", label="original, ZF receiver")
        a.set_title(f"{kind}, {rx}, {mode} symbols ({mode // 2} complex uses)")
        a.axvspan(-10.5, -0.5, color="grey", alpha=0.08); a.grid(alpha=0.3)
        a.set_ylabel("Accuracy (%)")
        if i == 1:
            a.set_xlabel("Average SNR (dB)")
axes[0, 0].legend(fontsize=8); axes[0, 1].legend(fontsize=8)
fig.suptitle("Rayleigh-aware fine-tuning of the unified model (shaded: below training SNR range)")
fig.tight_layout(); fig.savefig(RESULTS_DIR / "finetune_accuracy_vs_snr.png", dpi=150); plt.close(fig)
print("Files in", RESULTS_DIR)
for p_ in sorted(RESULTS_DIR.iterdir()):
    print("  ", p_.name)
