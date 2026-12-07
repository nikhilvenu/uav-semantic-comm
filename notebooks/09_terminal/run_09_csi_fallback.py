#!/usr/bin/env python3
"""ECE 527 Project 5 - 09: CSI-aware fallback under block fading (finish-plan item N8).

Usage:  python run_09_csi_fallback.py [--project-dir DIR]
Needs best_unified_semantic_model.pth in DIR/checkpoints/ or DIR/results/, and CIFAR-10 in DIR/datasets/
(downloaded if missing). Writes DIR/results/09_csi_fallback/. Evaluation only; runs on CUDA, Apple MPS or CPU.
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
RESULTS_DIR = PROJECT_DIR / "results" / "09_csi_fallback"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
DATA_ROOT = PROJECT_DIR / "datasets"
print("Project dir:", PROJECT_DIR)

# ======================================================================
# Notebook code cell 1
# ======================================================================
# Imports, seeds and configuration
import json, math, pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

SEED = 42
np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else
                      "mps" if torch.backends.mps.is_available() else "cpu")

SNR_GRID_DB = [-10, -5, 0, 5, 10, 15, 20]
CHANNELS = ["AWGN", "Rayleigh-block"]      # block fading: one h per 256-real block (128 complex uses)
N_REALIZATIONS = 3
CONF_THRESHOLD = 0.95                      # notebook 05 default
CSI_THRESHOLD_DB = 5.0                     # same 5 dB as the notebook 05 SNR rule, applied to the instantaneous SNR
CONF_SWEEP = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
CSI_SWEEP_DB = [-10, -5, 0, 5, 10, 15, 20, 25]
RANDOM_SWEEP = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
PARETO_SNRS_DB = [0, 10]

config = dict(SEED=SEED, SNR_GRID_DB=SNR_GRID_DB, CHANNELS=CHANNELS, N_REALIZATIONS=N_REALIZATIONS,
              CONF_THRESHOLD=CONF_THRESHOLD, CSI_THRESHOLD_DB=CSI_THRESHOLD_DB, CONF_SWEEP=CONF_SWEEP,
              CSI_SWEEP_DB=CSI_SWEEP_DB, RANDOM_SWEEP=RANDOM_SWEEP,
              channel_model="block 1 and block 2 (256 real symbols each) see independent h ~ CN(0,1); "
                            "zero-forcing or per-block LMMSE with perfect receiver CSI; no CSI at the transmitter",
              snr_definition="average received SNR per complex symbol, E|h|^2 = 1; instantaneous SNR = |h|^2 * SNR",
              accounting="block 1 always sent (128 complex uses); fallback adds block 2 (128 more)",
              test_set="full CIFAR-10 test set (10,000 images)")
with open(RESULTS_DIR / "config_09.json", "w") as f:
    json.dump(config, f, indent=2)
print("Device:", device)

# ======================================================================
# Notebook code cell 2
# ======================================================================
# Load the CIFAR-10 test set (reads the test batch directly when present)
tb = DATA_ROOT / "cifar-10-batches-py" / "test_batch"
if tb.exists():
    with open(tb, "rb") as f:
        d = pickle.load(f, encoding="bytes")
    X_np, y_np = d[b"data"].reshape(-1, 3, 32, 32), np.array(d[b"labels"])
else:
    from torchvision import datasets
    ds = datasets.CIFAR10(root=DATA_ROOT, train=False, download=True)
    X_np, y_np = ds.data.transpose(0, 3, 1, 2), np.array(ds.targets)
X_test = torch.from_numpy(X_np).float() / 255.0
y_test = torch.from_numpy(y_np).long()
assert len(y_test) == 10000
print("Test images:", tuple(X_test.shape))

# ======================================================================
# Notebook code cell 3
# ======================================================================
# Unified model from notebook 05 (same architecture; loaded read-only)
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

ckpt_path = next((p for p in [CHECKPOINT_DIR / "best_unified_semantic_model.pth",
                              PROJECT_DIR / "results" / "best_unified_semantic_model.pth"] if p.exists()), None)
assert ckpt_path is not None, "best_unified_semantic_model.pth not found in checkpoints/ or results/"
try:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
except Exception:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)   # team's own file
model = UnifiedModel()
model.load_state_dict(ck["model_state_dict"], strict=True)
model.to(device).eval()
print(f"Loaded {ckpt_path.parent.name}/{ckpt_path.name} (epoch {ck.get('epoch')})")

with torch.no_grad():
    FEATS = torch.cat([model.encoder(X_test[s:s + 1000].to(device)).cpu() for s in range(0, 10000, 1000)])

@torch.no_grad()
def classify(r, batch=2500):
    probs = torch.cat([F.softmax(model.classifier(r[s:s + batch].to(device)), 1).cpu()
                       for s in range(0, len(r), batch)])
    conf, pred = probs.max(1)
    return pred, conf

# ======================================================================
# Notebook code cell 4
# ======================================================================
# One 256-real block over AWGN or one Rayleigh fade, with zero-forcing at the receiver.
# Returns the equalized block and the instantaneous SNR (dB) the receiver measures from its CSI.
def power_normalize(z):
    return F.normalize(z, p=2, dim=1, eps=1e-12) * math.sqrt(z.shape[1])

def send_block(z, snr_db, kind, gen):
    x = power_normalize(z)
    B, K = x.shape
    c = torch.complex(x[:, 0::2], x[:, 1::2])
    sigma = math.sqrt(1.0 / 10 ** (snr_db / 10))
    noise = sigma * torch.complex(torch.randn(B, K // 2, generator=gen), torch.randn(B, K // 2, generator=gen))
    if kind == "AWGN":
        h = torch.ones(B, 1, dtype=torch.complex64)
    else:
        h = torch.complex(torch.randn(B, 1, generator=gen), torch.randn(B, 1, generator=gen)) / math.sqrt(2)
    c_hat = (h * c + noise) / h
    out = torch.empty_like(x)
    out[:, 0::2], out[:, 1::2] = c_hat.real, c_hat.imag
    inst_snr_db = snr_db + 10 * torch.log10(h.abs().pow(2).squeeze(1).clamp_min(1e-12))
    return out, inst_snr_db

# Unit test: average |h|^2 = 1, and AWGN instantaneous SNR equals the target
g = torch.Generator().manual_seed(0)
_, s_awgn = send_block(torch.randn(5000, 256), 10, "AWGN", g)
_, s_ray = send_block(torch.randn(20000, 256), 10, "Rayleigh-block", g)
assert torch.allclose(s_awgn, torch.full_like(s_awgn, 10.0))
mean_gain = (10 ** ((s_ray - 10) / 10)).mean().item()
print(f"Rayleigh mean |h|^2 = {mean_gain:.3f}")
assert abs(mean_gain - 1) < 0.03

# ======================================================================
# Notebook code cell 5
# ======================================================================
# Simulate every image once per (channel, SNR, realization): block 1 and block 2 are both drawn,
# and each policy decides per image whether block 2 was requested. Same draws for every policy.
# Two receivers: ZF (as in notebook 07) and per-block LMMSE, x_hat = h* y / (|h|^2 + sigma^2), which equals the
# ZF output scaled by g/(1+g), g = instantaneous SNR. LMMSE shrinks an unreliable block toward zero, which is
# the value the classifier was trained to see for a missing block.
RECEIVERS = ["ZF", "LMMSE"]

def simulate(kind, snr_db, gen):
    r1, g1 = send_block(FEATS[:, :256], snr_db, kind, gen)
    r2, g2 = send_block(FEATS[:, 256:], snr_db, kind, gen)
    out = {}
    for rx in RECEIVERS:
        if rx == "LMMSE":
            w1, w2 = [(10 ** (g / 10) / (1 + 10 ** (g / 10))).unsqueeze(1) for g in (g1, g2)]
            a1, a2 = w1 * r1, w2 * r2
        else:
            a1, a2 = r1, r2
        pred1, conf1 = classify(F.pad(a1, (0, 256)))        # 256 mode: zeros for the missing block (as in NB05)
        pred2, conf2 = classify(torch.cat([a1, a2], 1))     # both blocks
        out[rx] = dict(pred1=pred1, conf1=conf1, g1=g1, pred2=pred2, conf2=conf2, g2=g2)
    return out

def apply_policy(sim, mask):
    final = torch.where(mask, sim["pred2"], sim["pred1"])
    ok1, okf = sim["pred1"] == y_test, final == y_test
    return dict(accuracy=100 * okf.float().mean().item(),
                fallback_rate=100 * mask.float().mean().item(),
                avg_complex_uses=128 + 128 * mask.float().mean().item(),
                corrected=int((~ok1 & okf).sum()), introduced=int((ok1 & ~okf).sum()))

def policies(sim, gen):
    conf_mask = sim["conf1"] < CONF_THRESHOLD
    csi_mask = sim["g1"] < CSI_THRESHOLD_DB
    n = len(y_test)
    def random_mask(rate):
        return torch.rand(n, generator=gen) < rate
    return {
        "fixed_256": torch.zeros(n, dtype=torch.bool),
        "fixed_512": torch.ones(n, dtype=torch.bool),
        "confidence (NB05)": conf_mask,
        "csi": csi_mask,
        "csi_or_confidence": conf_mask | csi_mask,
        "random @ confidence rate": random_mask(conf_mask.float().mean().item()),
        "random @ csi rate": random_mask(csi_mask.float().mean().item()),
    }

rows, sims = [], {}
for kind in CHANNELS:
    for snr in SNR_GRID_DB:
        for rep in range(N_REALIZATIONS):
            gen = torch.Generator().manual_seed(SEED + 1000 * rep + 10 * (snr + 20) + (kind == "AWGN"))
            sim_rx = simulate(kind, snr, gen)
            for rx, sim in sim_rx.items():
                if snr in PARETO_SNRS_DB:
                    sims[(kind, rx, snr, rep)] = sim
                for name, mask in policies(sim, gen).items():
                    rows.append(dict(channel=kind, receiver=rx, snr_db=snr, realization=rep, policy=name,
                                     **apply_policy(sim, mask)))
    print("done:", kind)
raw = pd.DataFrame(rows)
raw.to_csv(RESULTS_DIR / "fallback_policies_raw.csv", index=False)
summary = (raw.groupby(["channel", "receiver", "snr_db", "policy"], sort=False)
              .agg(accuracy=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
                   fallback_rate=("fallback_rate", "mean"), avg_complex_uses=("avg_complex_uses", "mean"),
                   corrected=("corrected", "mean"), introduced=("introduced", "mean")).reset_index())
summary.to_csv(RESULTS_DIR / "fallback_policies_summary.csv", index=False)

# Sanity check against notebook 05 (500 images, AWGN 10 dB, threshold 0.95): fallback rate 32.2%, 78.6% accuracy
ref = summary[(summary.channel == "AWGN") & (summary.receiver == "ZF") & (summary.snr_db == 10) & (summary.policy == "confidence (NB05)")].iloc[0]
print(f"NB05 check, AWGN 10 dB confidence fallback: accuracy {ref.accuracy:.2f}% (NB05 78.6% on 500 imgs), "
      f"fallback {ref.fallback_rate:.1f}% (NB05 32.2%)")
assert abs(ref.fallback_rate - 32.2) < 6 and abs(ref.accuracy - 78.6) < 4, "does not reproduce notebook 05"

# ======================================================================
# Notebook code cell 6
# ======================================================================
# Diversity gain: how much the second block adds under block fading vs AWGN, per receiver
piv = summary.pivot_table(index=["channel", "receiver", "snr_db"], columns="policy", values="accuracy")
div = pd.DataFrame({"fixed_256": piv["fixed_256"], "fixed_512": piv["fixed_512"],
                    "gain_512_minus_256_pp": piv["fixed_512"] - piv["fixed_256"]}).reset_index()
div.to_csv(RESULTS_DIR / "diversity_gain.csv", index=False)
print(div.round(2).to_string(index=False))

# ======================================================================
# Notebook code cell 7
# ======================================================================
# Threshold sweeps at matched cost: accuracy vs average channel uses (Pareto view)
sweep = []
for (kind, rx, snr, rep), sim in sims.items():
    gen = torch.Generator().manual_seed(SEED + 7 + rep)
    for t in CONF_SWEEP:
        sweep.append(dict(channel=kind, receiver=rx, snr_db=snr, realization=rep, family="confidence", threshold=t,
                          **apply_policy(sim, sim["conf1"] < t)))
    for t in CSI_SWEEP_DB:
        sweep.append(dict(channel=kind, receiver=rx, snr_db=snr, realization=rep, family="csi", threshold=t,
                          **apply_policy(sim, sim["g1"] < t)))
    for t in RANDOM_SWEEP:
        sweep.append(dict(channel=kind, receiver=rx, snr_db=snr, realization=rep, family="random", threshold=t,
                          **apply_policy(sim, torch.rand(len(y_test), generator=gen) < t)))
sweep = (pd.DataFrame(sweep).groupby(["channel", "receiver", "snr_db", "family", "threshold"])
           [["accuracy", "fallback_rate", "avg_complex_uses", "corrected", "introduced"]].mean().reset_index())
sweep.to_csv(RESULTS_DIR / "threshold_sweep.csv", index=False)

# ======================================================================
# Notebook code cell 8
# ======================================================================
# Figures
show = ["fixed_256", "fixed_512", "confidence (NB05)", "csi", "random @ confidence rate"]
panels = [("AWGN", "ZF"), ("Rayleigh-block", "ZF"), ("Rayleigh-block", "LMMSE")]
fig, axes = plt.subplots(2, 3, figsize=(17, 9), sharex=True)
for j, (kind, rx) in enumerate(panels):
    for name in show:
        d = summary[(summary.channel == kind) & (summary.receiver == rx) & (summary.policy == name)]
        axes[0, j].errorbar(d.snr_db, d.accuracy, yerr=d.accuracy_std, marker="o", capsize=3, label=name)
        axes[1, j].plot(d.snr_db, d.avg_complex_uses, marker="o", label=name)
    axes[0, j].set_title(f"{kind}, {rx} receiver: accuracy")
    axes[1, j].set_title(f"{kind}, {rx} receiver: average complex channel uses")
    axes[0, j].set_ylabel("Accuracy (%)"); axes[1, j].set_ylabel("Complex channel uses / image")
    axes[1, j].set_xlabel("Average SNR (dB)")
    for a in axes[:, j]:
        a.grid(alpha=0.3); a.axvspan(-10.5, -0.5, color="grey", alpha=0.08)
axes[0, 0].legend(fontsize=8)
fig.suptitle("Fallback policies, unified model, full test set (shaded: below training SNR range)")
fig.tight_layout(); fig.savefig(RESULTS_DIR / "fallback_policies_vs_snr.png", dpi=150); plt.close(fig)

fig, axes = plt.subplots(len(RECEIVERS), len(PARETO_SNRS_DB), figsize=(12, 9))
for i, rx in enumerate(RECEIVERS):
    for j, snr in enumerate(PARETO_SNRS_DB):
        a = axes[i, j]
        for fam, mk in [("confidence", "o"), ("csi", "s"), ("random", "^")]:
            d = sweep[(sweep.channel == "Rayleigh-block") & (sweep.receiver == rx) & (sweep.snr_db == snr)
                      & (sweep.family == fam)].sort_values("avg_complex_uses")
            a.plot(d.avg_complex_uses, d.accuracy, marker=mk, label=fam)
        a.set_title(f"Block Rayleigh, {rx} receiver, {snr} dB"); a.set_xlabel("Average complex channel uses / image")
        a.set_ylabel("Accuracy (%)"); a.grid(alpha=0.3); a.legend(fontsize=8)
fig.suptitle("Accuracy vs channel cost when sweeping each policy's threshold")
fig.tight_layout(); fig.savefig(RESULTS_DIR / "fallback_pareto.png", dpi=150); plt.close(fig)

key = summary[summary.snr_db.isin([0, 10])].round(2)
print(key.to_string(index=False))
print("Files in", RESULTS_DIR)
for p in sorted(RESULTS_DIR.iterdir()):
    print("  ", p.name)

# ======================================================================
# Notebook code cell 9
# ======================================================================
# Diagnostic: how much each block carries on its own (AWGN 20 dB). Explains why a second, independently
# faded block cannot rescue a deeply faded first block with this classifier.
gen = torch.Generator().manual_seed(SEED + 99)
r1, _ = send_block(FEATS[:, :256], 20, "AWGN", gen)
r2, _ = send_block(FEATS[:, 256:], 20, "AWGN", gen)
diag = []
for name, r in [("block 1 only (block 2 zeroed)", torch.cat([r1, torch.zeros_like(r2)], 1)),
                ("block 2 only (block 1 zeroed)", torch.cat([torch.zeros_like(r1), r2], 1)),
                ("both blocks", torch.cat([r1, r2], 1))]:
    pred, conf = classify(r)
    diag.append(dict(input=name, accuracy=100 * (pred == y_test).float().mean().item(),
                     mean_confidence=100 * conf.mean().item()))
diag = pd.DataFrame(diag)
diag.to_csv(RESULTS_DIR / "block_contribution.csv", index=False)
print(diag.round(2).to_string(index=False))
