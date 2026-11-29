# Fourier-Domain Shadow Removal for Driving Scenes (Team OSR)

EN.520.612 Machine Learning for Signal Processing: course project
Team: Aadya Arora, Susim Roy, Suchir Kohli, Guoshan Wang

**Question:** Does Fourier-domain shadow removal reduce driving-perception errors without harming images that have no shadows?

**Hard deadline:** slides due **Mon 12/7, 12:00 noon ET**. **Results freeze: Thu 12/3, 23:59 ET.** After the freeze, only figures and the demo video. No new experiments.

---

## STATUS (the agent keeps this section up to date)

Last updated: _not started_

| ID | Task | Tier | Status | Output |
|----|------|------|--------|--------|
| S0 | Environment + data paths verified | 1 | TODO | |
| S1 | Eval script frozen (image metrics, YOLOP, UFLDv2) | 1 | TODO | |
| S2 | Reference numbers: YOLOP on original test images, UFLDv2 on raw CULane | 1 | TODO | |
| S3 | Baselines B0, B1, B2 | 1 | TODO | |
| S4 | Baseline B3 (pretrained ShadowFormer) | 1 | TODO | |
| S5 | Train A3, A1, A2 (3 seeds each) | 1 | TODO | |
| S6 | Image-quality table (synthetic test) | 1 | TODO | |
| S7 | YOLOP table (synthetic test) | 1 | TODO | |
| S8 | CULane lane F1 (shadow + normal splits) | 1 | TODO | |
| S9 | Qualitative figure (incl. 1 failure case) | 1 | TODO | |
| S10 | Window-size ablation for A3 (16 / 32 / 64) | 2 | TODO | |
| S11 | Overlapping-window (Hann) variant to remove seams | 2 | TODO | |
| S12 | Better real-image masks (pretrained shadow detector) for CULane | 2 | TODO | |
| S13 | Demo video: side-by-side raw vs de-shadowed with lane/YOLOP overlays | 3 | TODO | |

Status values: `TODO`, `RUNNING`, `DONE`, `FAILED (reason)`, `SKIPPED (reason)`.

---

## Repo layout

```
configs/          one YAML per experiment (model variant, seed, window size)
data/             scripts that build the dataset (NO image data in git)
osr/              model, losses, Fourier block, datasets
baselines/        B1 relighting, B2 FDA-style, B3 ShadowFormer wrapper
eval/             image metrics, YOLOP eval, UFLDv2/CULane eval
scripts/          launchers: train.sh, eval.sh, run_queue.sh
results/          small CSV/JSON results + figures (committed)
runs/             checkpoints + logs (NOT committed, see .gitignore)
PROGRESS.md       append-only log of what was done, when, and what happened
```

## Setup

Fill these in before starting (the agent checks they exist in S0):

```
BDD100K_ROOT=<path>       # 10k val images + labels
CULANE_ROOT=<path>        # official shadow + normal test splits
YOLOP_WEIGHTS=<path or download>
UFLDV2_WEIGHTS=<path or download>   # CULane model
SHADOWFORMER_WEIGHTS=<path or download>
EXISTING_CODE=<path>      # our dataset builder, model, Step-2 analysis
```

---

## Experiment specification (from the progress report)

### Data
- BDD100K val: 1,764 images labelled clear + daytime → 71 removed → **1,693**.
- Split by image: **1,208 train** (4,832 crops of 192×192, cut after splitting), **195 val**, **290 test**, at 640×360.
- Synthetic shadows in linear RGB: `I_c' = I_c · (1 − M(1 − k_c))`. M is a soft mask in [0,1], k in [0.3, 0.6], blue up to +0.1. Three types: tree canopy, vehicle, pole/overpass, placed near the road. The target is the unmodified image.
- Real shadows: 300 random images each from CULane's official **shadow** and **normal** test splits. Masks are estimated (brightness-based, or a detector in S12).
- **The split is fixed. Never re-split. Seeds for shadow rendering are fixed.**

### Model (A3, full)
- Small U-Net, about 1.86M params. Encoder channels 24/48/96, middle 192, decoder 96/48/24. Stride-2 conv down, bilinear up. Outputs an RGB correction added to the input. Input = image + mask.
- Each block has a spatial branch (two 3×3 convs) and a frequency branch. The frequency branch: non-overlapping 32×32 windows (replicate pad, capped at feature size) → `rfft2` per channel → `F' = F · exp(f_A + i g_P)`, where f_A and g_P are small 1×1 conv nets that also see the resized mask, bounded to ±3 and ±π/4, with zero-initialised last layers → `irfft2`. Concatenate the branches → 1×1 conv → residual.
- Loss: `L1(Ŷ,C) + 0.05·L1(|FŶ|,|FC|) + 0.01·mean(1−cos Δφ) + 0.1·(1−SSIM)`, one FFT per crop.
- AdamW, lr 2e-4, cosine decay, batch 8, about 4,800 iterations.

### Variants and baselines (all receive the same mask)
| Name | Method |
|------|--------|
| B0 | No removal (input as output) |
| B1 | Classical relighting: per-channel gain so the mean inside the shadow matches the road just outside (dilated mask), feathered by the soft mask |
| B2 | FDA-style: replace the shadow region's low-frequency amplitude with the reference road's, keep the phase; band size chosen on val |
| B3 | Pretrained ShadowFormer |
| A3 | Full model |
| A1 | Spatial branch only (same size, same iterations) |
| A2 | Amplitude edits only, phase frozen (g_P = 0) |

### Metrics
- **Image quality (synthetic test):** PSNR, SSIM, RMSE, each overall / inside shadow / outside shadow.
- **YOLOP (synthetic test, true masks, vehicles only):** drivable-area mIoU, vehicle mAP@0.5, missed-in-shadow (unmatched GT vehicles with >50% of the box in shadow), phantom rate (detections per 100 images with IoU < 0.3 to every GT vehicle and >50% of the box in shadow). Run on **original**, **shadowed** and **de-shadowed** images.
- **CULane (UFLDv2, estimated masks):** standard lane F1 (30-px lanes, IoU 0.5), raw vs de-shadowed, for **shadow** and **normal** splits. The normal split is the control: F1 must not drop.
- Report learned models as **mean ± std over 3 seeds**.

### Success criteria
Beats B0 and B1 inside shadows; phantom rate goes down; drivable mIoU and mAP move toward the original-image values; lane F1 improves on shadow images without dropping on normal images. **Negative results are fine and get reported honestly.**

---

## RESULTS (the agent fills these in from `results/*.csv`)

### Image quality: synthetic test (inside shadow / outside / overall)
_pending_

### YOLOP: synthetic test
_pending_

### CULane lane F1
_pending_

### Ablations (window size, overlapping windows)
_pending_

---

## How to run
_The agent fills this in with the exact commands that reproduce every table._
