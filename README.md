# SWCSAN: Stationary Wavelet-Based Conditional Subdomain Adaptation Network for Bearing Fault Diagnosis

Official core implementation (model architecture, dataset preprocessing, and training pipeline) for the paper:

> **A Stationary Wavelet-Based Conditional Subdomain Adaptation Network for Bearing Fault Diagnosis**  
> *Machines*, 2026, 14(11), 1352  
> DOI: [10.3390/machines14111352](https://doi.org/10.3390/machines14111352)

---

## Overview

Cross-operating-condition bearing fault diagnosis suffers from severe distribution shifts caused by variations in rotational speed and load. **SWCSAN** combines shift-invariant time-frequency decomposition, domain-robust statistical descriptors, and joint global-local unsupervised domain adaptation (UDA):

1. **Shift-Invariant Time-Frequency Representation (`dataset.py`)**:
   - Applies 4-level Stationary Wavelet Transform (SWT, `db4` wavelet) without downsampling to produce 8 shift-invariant sub-band channels (`cA`/`cD` across 4 levels).
   - Extracts 7 log-transformed time-domain fault-sensitive statistical descriptors (`LogRMS`, `LogKurtosis`, `LogCrestFactor`, `LogSkewness`, `LogImpulseFactor`, `LogClearanceFactor`, `LogShapeFactor`) to stabilize cross-load amplitude shifts.
   - Enforces strict temporal splitting and **zero-overlap slicing** (`stride = window_length`) on `test_inductive` splits to prevent data leakage.
   - Includes optional preprocessing ablations (`raw`, `dwt`, `vmd`).

2. **Hybrid Dual-Stream Backbone (`model.py`)**:
   - **WDCNN + ECA**: Wide first-layer 1D convolution (`kernel_size=64, stride=16`) for noise-robust low-frequency filtering, followed by narrow `3×1` convolutional blocks and Efficient Channel Attention (ECA).
   - **Deep–Statistical Feature Fusion**: Fuses the 128-D pooled CNN representation with the 7-D statistical descriptors into a unified 256-D latent representation.
   - Includes `vanilla_wdcnn` and `resnet18` (`ResNet1D_Backbone`) comparative backbones.

3. **Two-Stage Conditional & Subdomain Adaptation (`train.py`)**:
   - **Stage 1 (Warmup)**: Source-only supervised pre-training (default 20 epochs) to establish reliable initial target pseudo-labels.
   - **Stage 2 (Joint Alignment)**: Optimizes classification loss jointly with:
     - **CDAN** (Conditional Domain Adversarial Network with fixed random multilinear projection and Gradient Reversal Layer `ReverseLayerF`), and
     - **Confidence-Gated Multi-Kernel LMMD** (Local Maximum Mean Discrepancy with 5 Gaussian kernels `sigmas=[1, 2, 4, 8, 16]`, gating target pseudo-labels by `max_p > 0.8` to mitigate negative transfer, computed in `FP32` under AMP for numerical stability).

---

## Repository Structure

Only the core reproducible components are included in this repository:

| File | Description |
| :--- | :--- |
| `dataset.py` | Paderborn University (PU) bearing dataset loader (`PUDatasetDenseV8`), 4-level `db4` SWT decomposition, 7-D log statistical feature extraction, and strict non-overlapping test slicing. |
| `model.py` | `WDCNN_BackboneV2` (with ECA and statistical fusion), `DA_ModelV2`, Gradient Reversal Layer (`ReverseLayerF`), and comparative backbones (`WDCNN_Vanilla`, `ResNet1D_Backbone`). |
| `train.py` | End-to-end UDA training and evaluation pipeline (AdamW + CosineAnnealingLR + AMP + CDAN + confidence-gated FP32 LMMD + classification/confusion-matrix reporting). |
| `requirements.txt` | Core Python dependencies. |

---

## Reported Benchmark Summary

Evaluated across 6 cross-operating-condition transfer tasks on each benchmark dataset:

| Dataset | Cross-Condition Tasks | Mean Accuracy |
| :--- | :---: | :---: |
| **Paderborn University (PU)** | 6 transfer tasks | **98.67%** |
| **HUST Bearing Dataset** | 6 transfer tasks | **99.53%** |

---

## Requirements

```bash
pip install -r requirements.txt
```

Core dependencies: `torch`, `numpy`, `pandas`, `scikit-learn`, `PyWavelets`, `vmdpy`.

---

## Quick Start (PU Dataset)

Prepare `.npz` files named `{condition}_{code}.npz` (e.g., `A_K001.npz`, `B_KA01.npz`) containing 1D vibration signals under key `DE` (or `arr_0`), then run:

```bash
python train.py \
  --data_root /path/to/PU_npz \
  --task artificial \
  --source A \
  --target B \
  --attention eca \
  --pool gap \
  --activation leaky \
  --fusion concat \
  --epochs 100 \
  --warmup_epochs 20 \
  --conf_threshold 0.8
```

### Common Ablation Flags

- `--preprocess_type {swt,raw,dwt,vmd}`: Switch signal decomposition method.
- `--backbone_type {wdcnn_v2,resnet18,vanilla_wdcnn}`: Switch feature extractor backbone.
- `--no_physical`: Disable 7-D log statistical feature fusion.
- `--conf_threshold 0`: Disable confidence gating in LMMD.
- `--warmup_epochs 0`: Run end-to-end without source-only warmup.

---

## Citation

If you find this work helpful, please refer to the published paper:

- **Title**: A Stationary Wavelet-Based Conditional Subdomain Adaptation Network for Bearing Fault Diagnosis
- **Journal**: *Machines*, 2026, 14(11), 1352
- **DOI**: https://doi.org/10.3390/machines14111352
