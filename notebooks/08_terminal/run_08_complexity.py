#!/usr/bin/env python3
"""N7: complexity of the semantic systems vs the JPEG + channel-coded baseline.
Measures parameter counts, FLOPs, batch-1 latency (UAV side vs ground side), JPEG codec time,
and airtime / transmit energy from an explicit, stated model. Writes results/08_complexity/."""
import argparse, io, json, math, platform, statistics, sys, time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--project-dir", default=".")
p.add_argument("--device", default="cpu", help="cpu, mps or cuda (latency device)")
p.add_argument("--n-images", type=int, default=500, help="test images used for JPEG codec timing")
p.add_argument("--reps", type=int, default=500, help="timed repetitions for batch-1 latency")
args = p.parse_args()
sys.stdout.reconfigure(line_buffering=True)

PROJECT_DIR = Path(args.project_dir).expanduser().resolve()
DATA_ROOT = PROJECT_DIR / "datasets"
JPEG_DIR = PROJECT_DIR / "results" / "06_jpeg_baseline"
RESULTS_DIR = PROJECT_DIR / "results" / "08_complexity"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ======================================================================
# Notebook code cell 1
# ======================================================================
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode
from PIL import Image

SEED = 42
torch.manual_seed(SEED); np.random.seed(SEED)
device = torch.device(args.device)
SYMBOL_RATES = [1e6, 20e6]      # assumed complex symbol rates (1 MHz and 20 MHz links)
P_TX_W = 0.1                    # assumed UAV transmit power, 20 dBm
SIDE_BITS = 3                   # JPEG quality-level signalling, same as notebook 06
JPEG_QUALITIES = [5, 10, 20, 30, 50, 75, 90]   # same grid as notebook 06
BUDGETS_CU = [128, 256]         # complex channel uses per image (256 / 512 real symbols)
print("Device:", device, "| torch", torch.__version__, "|", platform.platform(), "|", platform.processor())

# ======================================================================
# Notebook code cell 2
# ======================================================================
# Same architecture as notebooks 01, 02, 05 and the notebook 06 pixel classifier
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

class PixelClassifier(nn.Module):   # notebook 06: whole model runs on the ground after JPEG decoding
    def __init__(self):
        super().__init__()
        self.encoder = SemanticEncoder(512); self.classifier = SemanticClassifier(512)
    def forward(self, x):
        return self.classifier(self.encoder(x))

# Complexity depends only on the architecture, so randomly initialised weights are used (no checkpoints needed)
def n_params(m):
    return sum(t.numel() for t in m.parameters())

def flops(m, x):
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        m(x)
    return fc.get_total_flops()

def latency_ms(fn, reps=args.reps, warmup=20):
    with torch.no_grad():
        for _ in range(warmup): fn()
        if device.type == "cuda": torch.cuda.synchronize()
        if device.type == "mps": torch.mps.synchronize()
        times = []
        for _ in range(reps):
            t0 = time.perf_counter(); fn()
            if device.type == "cuda": torch.cuda.synchronize()
            if device.type == "mps": torch.mps.synchronize()
            times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times), float(np.percentile(times, 95))

# ======================================================================
# Notebook code cell 3
# ======================================================================
# Neural parts: UAV encoder vs ground classifier, per latent size
x1 = torch.rand(1, 3, 32, 32, device=device)
rows = []
blocks = {
    "encoder_512 (unified / separate_512 / pixel-clf backbone)": SemanticEncoder(512),
    "encoder_256 (separate_256)": SemanticEncoder(256),
    "classifier_512": SemanticClassifier(512),
    "classifier_256": SemanticClassifier(256),
    "pixel_classifier (full, ground)": PixelClassifier(),
}
inputs = {"encoder": x1, "classifier_512": torch.rand(1, 512, device=device),
          "classifier_256": torch.rand(1, 256, device=device), "pixel": x1}
for name, m in blocks.items():
    m.to(device).eval()
    key = "pixel" if name.startswith("pixel") else ("encoder" if name.startswith("encoder") else name.split(" ")[0])
    x = inputs[key]
    torch.set_num_threads(1); med1, p95_1 = latency_ms(lambda: m(x))
    torch.set_num_threads(torch.get_num_threads() if device.type != "cpu" else max(1, __import__("os").cpu_count()))
    medN, p95_N = latency_ms(lambda: m(x))
    rows.append(dict(block=name, params=n_params(m), flops=flops(m, x),
                     latency_ms_1thread=med1, latency_ms_1thread_p95=p95_1,
                     latency_ms_allthreads=medN, latency_ms_allthreads_p95=p95_N))
    print(f"{name:58s} params {rows[-1]['params']:>9,d}  FLOPs {rows[-1]['flops']/1e6:8.2f} M  "
          f"lat {med1:6.3f} ms (1 thr) {medN:6.3f} ms (all)")
blocks_df = pd.DataFrame(rows)
blocks_df.to_csv(RESULTS_DIR / "neural_blocks.csv", index=False)

# ======================================================================
# Notebook code cell 4
# ======================================================================
# JPEG codec time on real CIFAR-10 test images (PIL, same settings as notebook 06: optimize=False, 4:2:0)
import pickle
tb = DATA_ROOT / "cifar-10-batches-py" / "test_batch"
if tb.exists():                 # read the test batch directly (no need for the full download)
    with open(tb, "rb") as f:
        test_data = pickle.load(f, encoding="bytes")[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
else:
    from torchvision import datasets
    test_data = datasets.CIFAR10(root=DATA_ROOT, train=False, download=True).data
imgs = [Image.fromarray(a) for a in test_data[: args.n_images]]
jpeg_rows = []
for q in JPEG_QUALITIES:
    enc_t, dec_t, blobs = [], [], []
    for im in imgs:
        t0 = time.perf_counter(); buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=q, optimize=False, subsampling=2)
        enc_t.append((time.perf_counter() - t0) * 1e3); blobs.append(buf.getvalue())
    for b in blobs:
        t0 = time.perf_counter(); Image.open(io.BytesIO(b)).convert("RGB").load()
        dec_t.append((time.perf_counter() - t0) * 1e3)
    jpeg_rows.append(dict(quality=q, encode_ms_median=statistics.median(enc_t), decode_ms_median=statistics.median(dec_t)))
    print(f"JPEG q={q:2d}: encode {jpeg_rows[-1]['encode_ms_median']:.3f} ms, decode {jpeg_rows[-1]['decode_ms_median']:.3f} ms")
jpeg_df = pd.DataFrame(jpeg_rows)
rate = pd.read_csv(JPEG_DIR / "jpeg_rate_table.csv")
jpeg_df = jpeg_df.merge(rate[["quality", "payload_bits_mean", "psnr_db_mean"]], on="quality", how="left")
jpeg_df.to_csv(RESULTS_DIR / "jpeg_codec_time.csv", index=False)

# ======================================================================
# Notebook code cell 5
# ======================================================================
# System-level table. Airtime t_air = channel uses / symbol rate; transmit energy E_tx = P_tx * t_air.
# At a fixed budget (128 or 256 complex uses) all systems use the same airtime by construction,
# so the difference between them is compute: where it runs (UAV vs ground) and how much.
B = blocks_df.set_index("block")
enc512, enc256 = B.loc[[i for i in B.index if i.startswith("encoder_512")][0]], B.loc["encoder_256 (separate_256)"]
clf512, clf256 = B.loc["classifier_512"], B.loc["classifier_256"]
pix = B.loc["pixel_classifier (full, ground)"]
jq = jpeg_df.set_index("quality")
jenc, jdec = jq["encode_ms_median"].median(), jq["decode_ms_median"].median()

systems = [
    ("unified (256 or 512 mode)", enc512, clf512, 0.0, 0.0),
    ("separate_256", enc256, clf256, 0.0, 0.0),
    ("separate_512", enc512, clf512, 0.0, 0.0),
    ("JPEG + channel code + pixel classifier", None, pix, jenc, jdec),
]
table = []
for name, uav, gnd, codec_enc, codec_dec in systems:
    for cu in BUDGETS_CU:
        if name == "separate_256" and cu != 128: continue
        if name == "separate_512" and cu != 256: continue
        r = dict(system=name, complex_channel_uses=cu,
                 uav_params=0 if uav is None else int(uav.params),
                 uav_flops=0 if uav is None else int(uav.flops),
                 uav_compute_ms=(codec_enc if uav is None else uav.latency_ms_1thread),
                 ground_params=int(gnd.params), ground_flops=int(gnd.flops),
                 ground_compute_ms=codec_dec + gnd.latency_ms_1thread)
        for rs in SYMBOL_RATES:
            t_air = cu / rs * 1e3
            r[f"airtime_ms_at_{rs/1e6:g}MBd"] = t_air
            r[f"tx_energy_uJ_at_{rs/1e6:g}MBd"] = P_TX_W * t_air * 1e3
            r[f"end_to_end_ms_at_{rs/1e6:g}MBd"] = r["uav_compute_ms"] + t_air + r["ground_compute_ms"]
        table.append(r)
complexity = pd.DataFrame(table)
complexity.to_csv(RESULTS_DIR / "complexity.csv", index=False)
pd.set_option("display.width", 200)
print(complexity[["system", "complex_channel_uses", "uav_params", "uav_flops", "uav_compute_ms",
                  "ground_params", "ground_compute_ms", "airtime_ms_at_1MBd", "end_to_end_ms_at_1MBd"]].to_string(index=False))

# ======================================================================
# Notebook code cell 6
# ======================================================================
# Variable-rate view for JPEG: complex uses actually needed to send each quality at 10 dB with an
# ideal code (eta = log2(1+SNR)), and the matching airtime / transmit energy.
eta10 = math.log2(1 + 10 ** (10 / 10))
jpeg_df["complex_uses_needed_at_10dB"] = (jpeg_df["payload_bits_mean"] + SIDE_BITS) / eta10
for rs in SYMBOL_RATES:
    jpeg_df[f"airtime_ms_at_{rs/1e6:g}MBd"] = jpeg_df["complex_uses_needed_at_10dB"] / rs * 1e3
    jpeg_df[f"tx_energy_uJ_at_{rs/1e6:g}MBd"] = P_TX_W * jpeg_df[f"airtime_ms_at_{rs/1e6:g}MBd"] * 1e3
jpeg_df.to_csv(RESULTS_DIR / "jpeg_codec_time.csv", index=False)
print(jpeg_df.round(3).to_string(index=False))

cfg = dict(device=str(device), torch=torch.__version__, platform=platform.platform(), processor=platform.processor(),
           cpu_threads_all=__import__("os").cpu_count(), reps=args.reps, n_images_jpeg=args.n_images,
           symbol_rates=SYMBOL_RATES, p_tx_w=P_TX_W, side_bits=SIDE_BITS,
           notes=["FLOPs from torch.utils.flop_counter (conv + linear only; 1 MAC = 2 FLOPs; BN/ReLU/pool not counted)",
                  "Latency = median of batch-1 forward passes; system table uses the 1-thread number (edge-like)",
                  "Random weights: complexity depends only on architecture",
                  "Unified 256 mode runs the full 512 encoder and sends the first 256 symbols, so compute is the same as 512 mode",
                  "Energy counts transmit power only; compute energy needs a measured device power and is not modelled"])
json.dump(cfg, open(RESULTS_DIR / "config_08.json", "w"), indent=2)
print("Saved to", RESULTS_DIR)
