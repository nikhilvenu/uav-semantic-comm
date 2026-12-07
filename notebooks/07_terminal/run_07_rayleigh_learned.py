#!/usr/bin/env python3
"""ECE 527 Project 5 - 07: Rayleigh fading + learned baselines (terminal version of the Colab notebook).

Usage:  python run_07_rayleigh_learned.py [--project-dir DIR]
Needs DIR/checkpoints/ with best_unified_semantic_model.pth, best_semantic_model_256.pth, best_semantic_model_512.pth
(the unified file may also sit in DIR/results/). Reads DIR/results/06_jpeg_baseline/ for the JPEG curves if present.
Writes DIR/results/07_rayleigh_learned/. Evaluation only; runs on CUDA, Apple MPS or CPU.
"""
import argparse, sys
sys.stdout.reconfigure(line_buffering=True)
import matplotlib
matplotlib.use("Agg")
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--project-dir", default=str(Path(__file__).resolve().parent))
args = ap.parse_args()
PROJECT_DIR = Path(args.project_dir).expanduser().resolve()
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints"
RESULTS_DIR = PROJECT_DIR / "results" / "07_rayleigh_learned"
JPEG_DIR = PROJECT_DIR / "results" / "06_jpeg_baseline"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
DATA_ROOT = PROJECT_DIR / "datasets"
print("Project dir:", PROJECT_DIR)

# ======================================================================
# Notebook code cell 2
# ======================================================================
# Imports, seeds and configuration
import json, math, random, shutil, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torchvision import datasets

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else
                      "mps" if torch.backends.mps.is_available() else "cpu")

SNR_GRID_DB = [-10, -5, 0, 5, 10, 15, 20]
CHANNELS = ["AWGN", "Rayleigh-block", "Rayleigh-fast"]
COHERENCE_CU = 128          # block fading: one h per 128 complex uses (one 256-real block)
N_REALIZATIONS = 3
ECE_BINS = 15

config = dict(SEED=SEED, SNR_GRID_DB=SNR_GRID_DB, CHANNELS=CHANNELS, COHERENCE_CU=COHERENCE_CU,
              N_REALIZATIONS=N_REALIZATIONS, ECE_BINS=ECE_BINS, equalizer="zero-forcing, perfect receiver CSI",
              snr_definition="average received SNR per complex symbol, E|h|^2 = 1")
with open(RESULTS_DIR / "config_07.json", "w") as f:
    json.dump(config, f, indent=2)
print("Device:", device)

# ======================================================================
# Notebook code cell 3
# ======================================================================
# Load the test set (reuse the Drive copy when available)
drive_copy = PROJECT_DIR / "datasets" / "cifar-10-batches-py"
if drive_copy.exists() and not (DATA_ROOT / "cifar-10-batches-py").exists():
    shutil.copytree(drive_copy, DATA_ROOT / "cifar-10-batches-py")
test_set = datasets.CIFAR10(root=DATA_ROOT, train=False,
                            download=not (DATA_ROOT / "cifar-10-batches-py").exists())
X_test = torch.from_numpy(test_set.data).permute(0, 3, 1, 2).float() / 255.0
y_test = torch.tensor(test_set.targets)
print("Test images:", tuple(X_test.shape))
assert len(y_test) == 10000

# ======================================================================
# Notebook code cell 4
# ======================================================================
# Encoder/classifier definitions identical to the original notebooks
class SemanticEncoder(nn.Module):            # Notebooks 1/2 (latent 256 or 512) and Notebook 5 (512)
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

class SemanticModel(nn.Module):              # encoder + classifier; the channel is applied separately below
    def __init__(self, latent_dim):
        super().__init__()
        self.encoder = SemanticEncoder(latent_dim)
        self.classifier = SemanticClassifier(latent_dim)

def find_checkpoint(name):
    for folder in [CHECKPOINT_DIR, PROJECT_DIR / "results"]:
        if (folder / name).exists():
            return folder / name
    raise FileNotFoundError(f"{name} not found in checkpoints/ or results/")

def load_model(name, latent_dim):
    path = find_checkpoint(name)
    try:
        ck = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        # Team's own checkpoint with numpy metadata: trusted file, so a full load is acceptable
        ck = torch.load(path, map_location="cpu", weights_only=False)
    model = SemanticModel(latent_dim)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.to(device).eval()
    print(f"Loaded {path.parent.name}/{path.name} (epoch {ck.get('epoch')})")
    return model

MODELS = {
    "unified": load_model("best_unified_semantic_model.pth", 512),
    "separate_256": load_model("best_semantic_model_256.pth", 256),
    "separate_512": load_model("best_semantic_model_512.pth", 512),
}

# ======================================================================
# Notebook code cell 5
# ======================================================================
# Complex baseband channel with optional Rayleigh fading and zero-forcing equalization
def channel(x, snr_db, kind, gen, return_stats=False):
    """x: (B, K) real symbols with unit average power. Returns equalized real symbols (B, K)."""
    B, K = x.shape
    assert K % 2 == 0
    c = torch.complex(x[:, 0::2], x[:, 1::2])                     # (B, K/2) complex channel uses
    n_cu = c.shape[1]
    sigma = math.sqrt(1.0 / 10 ** (snr_db / 10))                  # per-real noise std
    noise = sigma * torch.complex(torch.randn(B, n_cu, generator=gen), torch.randn(B, n_cu, generator=gen))
    if kind == "AWGN":
        h = torch.ones(B, n_cu, dtype=torch.complex64)
    else:
        n_h = n_cu if kind == "Rayleigh-fast" else math.ceil(n_cu / COHERENCE_CU)
        h = torch.complex(torch.randn(B, n_h, generator=gen), torch.randn(B, n_h, generator=gen)) / math.sqrt(2)
        if kind == "Rayleigh-block":
            h = h.repeat_interleave(COHERENCE_CU, dim=1)[:, :n_cu]
    y = h * c + noise
    c_hat = y / h                                                   # zero-forcing with perfect CSI
    out = torch.empty_like(x)
    out[:, 0::2], out[:, 1::2] = c_hat.real, c_hat.imag
    if return_stats:
        return out, (h * c).abs().pow(2).mean().item() / noise.abs().pow(2).mean().item()
    return out

def power_normalize(z):
    return F.normalize(z, p=2, dim=1, eps=1e-12) * math.sqrt(z.shape[1])

# Unit test: measured average received SNR matches the target on every channel
g = torch.Generator().manual_seed(0)
x = power_normalize(torch.randn(4000, 256))
for kind in CHANNELS:
    for s in [-10, 0, 10, 20]:
        _, snr_lin = channel(x, s, kind, g, return_stats=True)
        meas = 10 * math.log10(snr_lin)
        print(f"{kind:15s} target {s:4d} dB | measured {meas:6.2f} dB")
        assert abs(meas - s) < 0.25, "SNR definition mismatch"

# ======================================================================
# Notebook code cell 6
# ======================================================================
# Encode the test set once per model, then simulate the channel many times
@torch.no_grad()
def encode(model, X, batch=1000):
    return torch.cat([model.encoder(X[s:s + batch].to(device)).cpu() for s in range(0, len(X), batch)])

@torch.no_grad()
def classify(model, r, batch=2000):
    probs = torch.cat([F.softmax(model.classifier(r[s:s + batch].to(device)), 1).cpu()
                       for s in range(0, len(r), batch)])
    conf, pred = probs.max(1)
    return pred, conf

FEATS = {name: encode(m, X_test) for name, m in MODELS.items()}

def transmit(system, snr_db, kind, gen):
    if system == "unified_256":
        r1 = channel(power_normalize(FEATS["unified"][:, :256]), snr_db, kind, gen)
        return "unified", F.pad(r1, (0, 256))
    if system == "unified_512":
        r1 = channel(power_normalize(FEATS["unified"][:, :256]), snr_db, kind, gen)
        r2 = channel(power_normalize(FEATS["unified"][:, 256:]), snr_db, kind, gen)
        return "unified", torch.cat([r1, r2], 1)
    name = system                                           # separate_256 / separate_512
    return name, channel(power_normalize(FEATS[name]), snr_db, kind, gen)

SYSTEMS = {"unified_256": 256, "unified_512": 512, "separate_256": 256, "separate_512": 512}   # real symbols

def ece(conf, correct, bins=ECE_BINS):
    edges = torch.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.float().mean().item() * abs(conf[m].mean().item() - correct[m].float().mean().item())
    return 100 * total

# ======================================================================
# Notebook code cell 7
# ======================================================================
# Main evaluation loop
rows, per_image = [], {}
t0 = time.time()
for system, n_real in SYSTEMS.items():
    for kind in CHANNELS:
        for snr in SNR_GRID_DB:
            accs, confs, eces = [], [], []
            for r in range(N_REALIZATIONS):
                gen = torch.Generator().manual_seed(SEED * 1000 + 100 * r + (snr + 20) + 7 * CHANNELS.index(kind))
                model_name, received = transmit(system, snr, kind, gen)
                pred, conf = classify(MODELS[model_name], received)
                correct = pred == y_test
                accs.append(100 * correct.float().mean().item())
                confs.append(100 * conf.mean().item())
                eces.append(ece(conf, correct))
                if r == 0 and system.startswith("unified"):
                    per_image[f"{system}|{kind}|{snr}"] = (pred.numpy().astype(np.int8), conf.numpy().astype(np.float16))
            rows.append({"system": system, "real_symbols": n_real, "complex_channel_uses": n_real // 2,
                         "channel": kind, "snr_db": snr, "accuracy_pct": np.mean(accs),
                         "accuracy_std": np.std(accs, ddof=1), "mean_confidence_pct": np.mean(confs),
                         "ece_pct": np.mean(eces), "in_training_range": (kind == "AWGN") and (0 <= snr <= 20)})
        print(f"{system:13s} {kind:15s} done ({time.time() - t0:.0f}s)")

res = pd.DataFrame(rows)
res.to_csv(RESULTS_DIR / "learned_channel_eval_all.csv", index=False)
res[res.system.str.startswith("unified")].to_csv(RESULTS_DIR / "rayleigh_unified.csv", index=False)
res[res.system.str.startswith("separate")].to_csv(RESULTS_DIR / "learned_baseline_matched.csv", index=False)
np.savez_compressed(RESULTS_DIR / "unified_per_image_predictions.npz", labels=y_test.numpy(),
                    **{k.replace("|", "__"): np.stack([v[0], v[1].astype(np.float32)]) for k, v in per_image.items()})
pivot = res.pivot_table(index=["system", "channel"], columns="snr_db", values="accuracy_pct").round(2)
print(pivot.to_string())

# ======================================================================
# Notebook code cell 8
# ======================================================================
# Reproduction check
ref_path = PROJECT_DIR / "results" / "unified_rate_comparison.csv"
if not ref_path.exists():
    ref_path = PROJECT_DIR / "unified_rate_comparison.csv"
if ref_path.exists():
    ref = pd.read_csv(ref_path)
    for _, r in ref.iterrows():
        ours = res[(res.system == f"unified_{int(r.Symbols)}") & (res.channel == "AWGN") & (res.snr_db == r["SNR (dB)"])].accuracy_pct.item()
        diff = ours - r["Accuracy (%)"]
        print(f"{int(r.Symbols)} sym, {int(r['SNR (dB)']):2d} dB: NB5 {r['Accuracy (%)']:.2f}% | here {ours:.2f}% | diff {diff:+.2f}")
        assert abs(diff) < 1.5, "AWGN result does not reproduce Notebook 5; check the checkpoint and channel code"
else:
    print("unified_rate_comparison.csv not found; skipping.")

# ======================================================================
# Notebook code cell 9
# ======================================================================
# Figure 1: all methods at matched channel uses, AWGN and Rayleigh
jpeg = None
if (JPEG_DIR / "jpeg_baseline_awgn.csv").exists():
    jpeg = pd.concat([pd.read_csv(JPEG_DIR / "jpeg_baseline_awgn.csv"), pd.read_csv(JPEG_DIR / "jpeg_baseline_rayleigh.csv")])
styles = {"AWGN": "-", "Rayleigh-block": "--", "Rayleigh-fast": ":"}
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
for ax, n_cu in zip(axes, [128, 256]):
    for system, color, label in [(f"unified_{2*n_cu}", "C2", "Unified semantic"),
                                 (f"separate_{2*n_cu}", "C0", f"Separately trained ({2*n_cu})")]:
        for kind in CHANNELS:
            d = res[(res.system == system) & (res.channel == kind)]
            ax.errorbar(d.snr_db, d.accuracy_pct, yerr=d.accuracy_std, ls=styles[kind], marker="o", ms=4,
                        color=color, capsize=2, label=f"{label}, {kind}")
    if jpeg is not None:
        for kind in ["AWGN", "Rayleigh-block"]:
            d = jpeg[(jpeg.channel == kind) & (jpeg.complex_channel_uses == n_cu)]
            ax.plot(d.snr_db, d.accuracy_pct, ls=styles[kind], marker="s", ms=4, color="C3",
                    label=f"JPEG + ideal coding, {kind}")
    ax.axvspan(-11, -0.5, color="gray", alpha=0.08)
    ax.axhline(10, color="gray", ls=":", lw=1)
    ax.set_title(f"{n_cu} complex channel uses per image ({2*n_cu} real symbols)")
    ax.set_xlabel("Average SNR (dB)"); ax.set_xticks(SNR_GRID_DB); ax.grid(alpha=0.3)
axes[0].set_ylabel("Test accuracy (%)"); axes[0].set_ylim(0, 100)
axes[1].legend(fontsize=7, loc="lower right", ncol=1)
fig.suptitle("CIFAR-10 accuracy vs SNR at matched channel uses (shaded: below training SNR range)")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "all_methods_accuracy_vs_snr.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ======================================================================
# Notebook code cell 10
# ======================================================================
# Figure 2: reliability under fading (unified model): accuracy vs confidence, and ECE
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for kind in CHANNELS:
    for system, color in [("unified_256", "C2"), ("unified_512", "C1")]:
        d = res[(res.system == system) & (res.channel == kind)]
        axes[0].plot(d.snr_db, d.mean_confidence_pct - d.accuracy_pct, ls=styles[kind], marker="o", ms=4,
                     color=color, label=f"{system}, {kind}")
        axes[1].plot(d.snr_db, d.ece_pct, ls=styles[kind], marker="o", ms=4, color=color, label=f"{system}, {kind}")
axes[0].axhline(0, color="gray", lw=1)
axes[0].set_ylabel("Mean confidence − accuracy (pp)"); axes[0].set_title("Overconfidence")
axes[1].set_ylabel("ECE (%)"); axes[1].set_title("Expected calibration error (15 bins)")
for ax in axes:
    ax.set_xlabel("Average SNR (dB)"); ax.set_xticks(SNR_GRID_DB); ax.grid(alpha=0.3)
axes[1].legend(fontsize=7)
fig.tight_layout()
fig.savefig(RESULTS_DIR / "unified_reliability_vs_snr.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ======================================================================
# Notebook code cell 11
# ======================================================================
# Key numbers for the report
def acc(system, kind, snr):
    return res[(res.system == system) & (res.channel == kind) & (res.snr_db == snr)].accuracy_pct.item()
for snr in [-10, -5, 0, 10, 20]:
    short = {"AWGN": "AWGN", "Rayleigh-block": "block", "Rayleigh-fast": "fast"}
    print(f"{snr:4d} dB | " + " | ".join(f"{s} {short[k]}: {acc(s, k, snr):5.1f}%" for s in ["unified_256", "unified_512"] for k in CHANNELS))
print("\nRayleigh-block loss vs AWGN at 10 dB:")
for s in SYSTEMS:
    print(f"  {s:13s} {acc(s, 'AWGN', 10) - acc(s, 'Rayleigh-block', 10):5.2f} pp "
          f"(fast fading: {acc(s, 'AWGN', 10) - acc(s, 'Rayleigh-fast', 10):5.2f} pp)")
print("\nFiles in", RESULTS_DIR)
for p in sorted(RESULTS_DIR.iterdir()):
    print("  ", p.name)
