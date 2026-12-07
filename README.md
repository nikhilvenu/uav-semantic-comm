# uav-semantic-comm

Task-oriented generative semantic communication for UAV-to-ground image classification. ECE 627/527 (Fall 2026), Project Assignment 5, UMass Amherst.

Nikhil Venugopal, AJ El-Hout

Overview

A UAV sends images to a ground station over a bandwidth-limited wireless link. Since the ground station mostly needs the class label rather than an exact copy of the image, we send a compact task-relevant representation instead of full image data. The receiver uses a generative model to infer or rebuild useful content, and the system adapts how much it sends based on channel quality and mission priority.

We compare against a conventional compression + channel coding pipeline and a non-generative learned autoencoder (DeepJSCC-style) baseline.

References
E. Grassucci, S. Barbarossa, and D. Comminiello, "Generative Semantic Communication: Diffusion Models Beyond Bit Recovery," IEEE Transactions on Cognitive Communications and Networking, vol. 12, pp. 8171-8185, 2026.

## Repository layout

Notebooks run in Colab against the team Drive folder `ECE527_Project5` (paths under `/content/drive/MyDrive/ECE527_Project5`).

| Path | What it is |
|---|---|
| `ECE527_Project.ipynb` | Original end-to-end semantic communication pipeline |
| `ECE627_Project_Proposal.md` | Project proposal |
| `notebooks/ECE527-Basic_Semantic_Comms.ipynb` | Notebook 1: semantic encoder + classifier over AWGN, 256-symbol latent |
| `notebooks/SemanticRateComparison.ipynb` | Notebook 2: 512-symbol model and 256 vs 512 symbol rate comparison |
| `notebooks/03_Generative_Receiver.ipynb` | Conditional VAE generative receiver and reconstruction vs SNR |
| `notebooks/04_Mission_Aware_Adaptation.ipynb` | Mission-aware rate adaptation and confidence-based fallback |
| `notebooks/05_Unified_Adaptive_Semantic_Encoder.ipynb` | Unified adaptive encoder (256/512 modes in one model) |
| `notebooks/06_JPEG_Channel_Coded_Baseline.ipynb` | JPEG + channel-coded baseline vs the unified semantic model, matched by complex channel uses (AWGN and block Rayleigh) |
| `notebooks/06_terminal/` | Same experiment as a terminal script (`python run_06_jpeg_baseline.py --project-dir <dir>`), plus `requirements.txt` |
| `notebooks/07_Rayleigh_and_Learned_Baselines.ipynb` | Unified and separately trained 256/512 models under AWGN, block and fast Rayleigh fading, with calibration (ECE) |
| `notebooks/07_terminal/` | Terminal version of notebook 07 (evaluation only, needs the trained checkpoints) |
| `notebooks/08_Complexity.ipynb`, `notebooks/08_terminal/` | Parameters, FLOPs, batch-1 latency (UAV side vs ground side), JPEG codec time, airtime and transmit energy |
| `notebooks/09_CSI_Aware_Fallback.ipynb`, `notebooks/09_terminal/` | Confidence, CSI and random fallback under AWGN and block Rayleigh, ZF vs LMMSE receiver, diversity gain of block 2 |
| `notebooks/10_DeepJSCC_Baseline.ipynb`, `notebooks/10_terminal/` | Small DeepJSCC autoencoder baseline (MSE-trained, 128/256 channel uses) classified by the notebook 06 pixel classifier |
| `notebooks/11_Rayleigh_Aware_Finetune.ipynb`, `notebooks/11_terminal/` | Fine-tuning the unified model with block-Rayleigh training (classifier-only and full), with an AWGN-only control |
| `results/*.csv`, `results/*.png` | Results from notebooks 1–5 (accuracy vs SNR, rate comparison, VAE reconstruction, fallback, unified model, training histories) |
| `results/06_jpeg_baseline/`, `results/07_rayleigh_learned/`, `results/08_complexity/`, `results/09_csi_fallback/`, `results/10_deepjscc/`, `results/11_rayleigh_finetune/` | CSVs, figures, configs and run logs from notebooks 06–11 |

Datasets and model checkpoints (`.pth`, except the two small training-history files) are not in git; they live in the team Google Drive folder (`checkpoints/` and `results/`).
