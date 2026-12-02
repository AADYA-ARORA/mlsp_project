# Fourier-Domain Shadow Removal for Driving Scenes (Team OSR)

Course project for EN.520.612 Machine Learning for Signal Processing (Johns Hopkins).

**Team:** Aadya Arora, Susim Roy, Suchir Kohli, Guoshan Wang

## Question

Does Fourier-domain shadow removal reduce driving-perception errors (phantom obstacles, missed vehicles, lost lanes) without harming images that have no shadows?

Hard shadows on the road confuse perception models: a dark tree canopy can look like an obstacle, and a lane marking under an overpass can disappear. A shadow is mostly a smooth, local, multiplicative change in brightness and colour, which shows up as structured changes in the local Fourier amplitude and phase. We test whether a small network that edits windowed Fourier coefficients, guided by a shadow mask, removes shadows better than spatial-only or classical alternatives, and whether that helps downstream lane detection (UFLDv2) and drivable-area / vehicle detection (YOLOP).

---

## Method

### Data
- **BDD100K val:** the 1,764 images labelled clear + daytime, minus 71 images with too little visible road or no valid place to put a shadow, leaving **1,693**.
- **Split by image:** ~1,208 train (4 random 192×192 crops each, cut after splitting), ~195 val, ~290 test, all at 640×360. The split files and seeds are fixed and committed under `data/splits/`.
- **Synthetic shadows** in linear RGB: `I_c' = I_c · (1 − M(1 − k_c))`, where M is a soft mask in [0,1], k ∈ [0.3, 0.6] and the blue channel gets up to +0.1 (skylight). Three shadow types: tree canopy, vehicle, pole/overpass, placed near the road. The target is the unmodified image.
- **Real shadows:** 300 images each from CULane's official **shadow** and **normal** test splits, drawn with a fixed seed (`data/splits/culane_{shadow,normal}_300.txt`). The normal split is the do-no-harm control.

### Model (A3)
- Small U-Net, about 1.86M parameters. Encoder 24/48/96, bottleneck 192, decoder 96/48/24; stride-2 conv down, bilinear up. Input = image + mask; output = an RGB correction added to the input.
- Each block has a spatial branch (two 3×3 convs) and a frequency branch: non-overlapping 32×32 windows → `rfft2` per channel → `F' = F · exp(f_A + i·g_P)`, where f_A and g_P are small 1×1-conv nets that also see the resized mask, bounded to ±3 and ±π/4, with zero-initialised last layers → `irfft2`. The two branches are concatenated, mixed by a 1×1 conv and added back as a residual.
- Loss: `L1(Ŷ,C) + 0.05·L1(|FŶ|,|FC|) + 0.01·mean(1 − cos Δφ) + 0.1·(1 − SSIM)`.
- AdamW, cosine decay, batch 8, 4,800 iterations; learning rate chosen on val from {1e-4, 2e-4, 4e-4} for each variant.

### Variants and baselines (all receive the same mask)
| Name | Method |
|------|--------|
| B0 | No removal (input as output) |
| B1 | Classical relighting: per-channel gain so the mean inside the shadow matches the road just outside, feathered by the soft mask |
| B2 | FDA-style: swap the shadow region's low-frequency amplitude for a nearby road patch's, keep the phase; band size chosen on val |
| B3 | Pretrained ShadowFormer (ISTD+ weights) |
| A1 | Spatial branch only (similar size, same iterations) |
| A2 | Amplitude edits only (phase frozen, g_P = 0) |
| A3 | Full model |

### Metrics
- **Image quality (synthetic test):** PSNR, SSIM, RMSE; overall, inside the shadow and outside it. Learned models are reported as mean ± std over 3 seeds, with paired bootstrap 95% CIs (1,000 resamples) for the key comparisons.
- **YOLOP (synthetic test):** drivable-area mIoU, vehicle mAP@0.5, missed-in-shadow (unmatched GT vehicles with > 50% of the box in shadow) and phantom rate (detections per 100 images with IoU < 0.3 to every GT vehicle and > 50% of the box in shadow), on original, shadowed and every method's output.
- **CULane (UFLDv2, estimated masks):** standard lane F1 (30-px lanes, IoU 0.5), raw vs every method, shadow and normal splits.

---

## Repo layout

```
data/        dataset building, split files and checks (no images in git)
osr/         model, losses, Fourier block, datasets
baselines/   B0/B1/B2 classical baselines, B3 ShadowFormer wrapper
eval/        image metrics, YOLOP eval, UFLDv2/CULane eval, bootstrap
configs/     one YAML per experiment
scripts/     training/eval launchers, make_tables.py, figures
tests/       unit tests for metrics and baselines
results/     CSV/JSON results, figures/, demo/, slides/
runs/        checkpoints and logs (not in git)
```

## Setup

```
PY=/mnt/store/aarora24/mlsp_shadow/venv/bin/python      # Python venv (torch 2.4.1+cu121)
BDD100K_ROOT=data/raw/bdd100k/dronefreak_BDD100K         # drivable masks in data/raw/bdd100k/dronefreak_drivable
CULANE_ROOT=data/raw/culane                              # shadow split = list/test_split/test3_shadow.txt
YOLOP_WEIGHTS=weights/YOLOP/weights/End-to-end.pth
UFLDV2_WEIGHTS=weights/culane_res34.pth                  # CULane ResNet-34
SHADOWFORMER_WEIGHTS=weights/shadowformer_istdplus.pth   # ISTD+
```

`runs/`, `data/raw/` and `weights/` are symlinks to `/mnt/store/aarora24/mlsp_shadow/` (large files live there, not in the repo).

Note on the BDD100K drivable masks: the `*_drivable_id.png` files use 0 = background, 1 = direct, 2 = alternative (checked against the colour masks); ground-truth drivable area is id 1 or 2.

---

## Results

All tables below are generated by `scripts/make_tables.py` from `results/*.csv`.

### Image quality: synthetic test
| Method | Seeds | PSNR in (dB) | PSNR all (dB) | PSNR out (dB) | SSIM in | RMSE in (0-255) |
|---|---|---|---|---|---|---|
| B0 | 1 | 19.70 | 33.34 | 50.07 | 0.8611 | 28.57 |
| B1 | 1 | 29.97 | 43.02 | 56.05 | 0.9628 | 10.66 |
| B2 | 1 | 18.88 | 32.26 | 45.02 | 0.7104 | 33.79 |
| B3 | 1 | 29.24 | 37.37 | 39.54 | 0.9568 | 9.47 |
| A1 | 3 | **32.59 ± 0.11** | 46.16 ± 0.09 | 62.59 ± 0.17 | 0.9824 ± 0.0006 | 7.19 ± 0.03 |
| A2 | 1 | 32.41 | 46.01 | 62.60 | 0.9815 | 7.23 |
| A3 | 1 | **32.59** | 46.14 | 62.36 | 0.9830 | 7.15 |

Synthetic test set (288 images, 640x360), exact masks. Learned models: mean ± std over seeds. in/out = pixels with mask >= 0.5 / < 0.5.

### YOLOP: synthetic test
| Split | Method | Runs | Images | Drivable mIoU (%) | Vehicle mAP@0.5 (%) | Recall@0.25 (%) | Missed-in-shadow (%) | Phantoms / 100 img |
|---|---|---|---|---|---|---|---|---|
| synth_test | original | 1 | 288 | 91.19 | 76.26 | 72.98 | 19.13 | 3.12 |
| synth_test | shadowed | 1 | 288 | 90.85 | 76.33 | 73.10 | 20.87 | 2.78 |
| synth_test | B1 | 1 | 288 | 91.11 | 76.27 | 72.92 | 19.13 | 3.12 |
| synth_test | B2 | 1 | 288 | 88.50 | 74.99 | 71.54 | 47.83 | 1.39 |
| synth_test | B3 | 1 | 288 | 91.10 | 75.97 | 72.84 | 20.87 | 3.82 |
| synth_test | A1 | 3 | 288 | 91.18 ± 0.01 | 76.30 ± 0.02 | 72.95 ± 0.06 | 19.71 ± 0.50 | 3.24 ± 0.20 |
| synth_test | A2 | 1 | 288 | 91.18 | 76.23 | 72.92 | 20.00 | 2.78 |
| synth_test | A3 | 1 | 288 | 91.18 | 76.32 | 72.98 | 19.13 | 3.47 |
| val_clearday_1764 | original | 1 | 1764 | 91.55 | 76.84 | 73.44 | – | – |

YOLOP End-to-end, vehicles = car/bus/truck/train. mAP at conf 0.001 / NMS 0.6; recall, missed and phantoms at conf 0.25 / NMS 0.45. `synth_test` = our synthetic test set (original = clean, shadowed = input); `val_clearday_1764` = all clear+daytime BDD100K val images (S2 reference).

### CULane lane F1
| Split | Method | Runs | Images | Precision | Recall | F1 (%) | ΔF1 vs raw |
|---|---|---|---|---|---|---|---|
| shadow_300 | raw | 1 | 300 | 0.752 | 0.708 | 72.94 |  |
| shadow_300 | B1 | 1 | 300 | 0.705 | 0.643 | 67.27 | -5.67 |
| shadow_300 | B2 | 1 | 300 | 0.700 | 0.637 | 66.70 | -6.24 |
| shadow_300 | B3 | 1 | 300 | 0.717 | 0.661 | 68.77 | -4.17 |
| shadow_300 | A1 | 1 | 300 | 0.736 | 0.686 | 71.03 | -1.91 |
| shadow_300 | A2 | 1 | 300 | 0.738 | 0.685 | 71.08 | -1.86 |
| shadow_300 | A3 | 1 | 300 | 0.736 | 0.683 | 70.85 | -2.09 |
| shadow_300 | A3yx | 1 | 300 | 0.735 | 0.685 | 70.92 | -2.02 |
| normal_300 | raw | 1 | 300 | 0.926 | 0.927 | 92.61 |  |
| normal_300 | B1 | 1 | 300 | 0.925 | 0.925 | 92.46 | -0.15 |
| normal_300 | B2 | 1 | 300 | 0.924 | 0.921 | 92.25 | -0.37 |
| normal_300 | B3 | 1 | 300 | 0.932 | 0.933 | 93.21 | +0.60 |
| normal_300 | A1 | 1 | 300 | 0.927 | 0.928 | 92.71 | +0.10 |
| normal_300 | A2 | 1 | 300 | 0.928 | 0.928 | 92.76 | +0.14 |
| normal_300 | A3 | 1 | 300 | 0.926 | 0.927 | 92.61 | +0.00 |
| shadow_full | raw | 1 | 930 | 0.773 | 0.729 | 75.08 |  |
| normal_full | raw | 1 | 9621 | 0.929 | 0.923 | 92.60 |  |
| csynth | shadowed | 1 | 300 | 0.918 | 0.919 | 91.82 | -0.79 |
| csynth | raw | 1 | 300 | 0.926 | 0.927 | 92.61 |  |

UFLDv2 CULane ResNet-34, no TTA, Python CULane F1 (30-px lanes, IoU 0.5). Methods use estimated masks (eval/shadow_mask.py) at half resolution; the correction is upsampled and added to the full frame. `*_300` = fixed 300-image subsets (seed 300); `*_full` = complete official category lists (S2 reference).

### Ablations and robustness
**Step-2 oracle (val, inside-shadow PSNR in dB; the oracle knows the clean image):**

| Window | Amplitude-only oracle | Phase-only oracle | Per-window gain oracle | Shadowed input |
|---|---|---|---|---|
| 8 | 40.72 | 19.81 | 34.22 | 19.57 |
| 16 | 35.97 | 20.26 | 30.18 | 19.57 |
| 32 | 32.18 | 21.22 | 26.79 | 19.57 |
| 64 | 29.30 | 22.32 | 24.26 | 19.57 |
| 128 | 27.00 | 23.77 | 21.93 | 19.57 |
| global | 25.73 | 25.30 | 19.94 | 19.57 |

**Learning-rate sweep (val, seed 0, 4,800 iterations; the best lr per variant is used for all seeds):**

| Variant | Params | lr | Val PSNR in (dB) | Val SSIM in |
|---|---|---|---|---|
| A1 | 1,793,775 | 0.0001 | 31.70 | 0.9765 |
| A1 | 1,793,775 | 0.0002 | 32.07 | 0.9803 |
| A1 | 1,793,775 | 0.0004 | 32.31 | 0.9823 |
| A2 | 1,805,405 | 0.0001 | 31.64 | 0.9752 |
| A2 | 1,805,405 | 0.0002 | 31.92 | 0.9780 |
| A2 | 1,805,405 | 0.0004 | 32.20 | 0.9808 |
| A3 | 1,849,323 | 0.0001 | 31.75 | 0.9753 |
| A3 | 1,849,323 | 0.0002 | 32.12 | 0.9787 |
| A3 | 1,849,323 | 0.0004 | 32.41 | 0.9822 |

**Window size, overlapping windows and longer training (synthetic test):**

| Model | Seeds | PSNR in (dB) | PSNR all (dB) | SSIM in |
|---|---|---|---|---|
| A3 | 1 | 32.59 | 46.14 | 0.9830 |

A3w16 / A3w64 / A3wglobal = A3 with 16 / 64 / global windows (A3 = 32). A3ov = 50%-overlap sqrt-Hann windows. *long = 20,000 iterations (seed 0).

**Mask robustness (synthetic test, PSNR inside the true shadow, dB; the method sees the perturbed mask):**

| Method | exact | dilate3 | dilate7 | dilate15 | erode3 | erode7 | erode15 | estimated | noisy |
|---|---|---|---|---|---|---|---|---|---|
| B1 | 29.97 | 26.99 | 25.39 | 23.41 | 27.78 | 22.80 | 19.83 | 20.37 | 25.21 |
| A1 | 32.59 ± 0.11 | – | – | – | 28.12 | 23.61 | 20.73 | – | – |


### Runtime
_pending_

---

## How to run

```
PY=/mnt/store/aarora24/mlsp_shadow/venv/bin/python
```

Unit tests:
```
$PY -m pytest -q tests
```

Regenerate the results tables in this README:
```
$PY scripts/make_tables.py
```

UFLDv2 lane F1 on raw CULane (writes `results/culane_f1.csv`):
```
CUDA_VISIBLE_DEVICES=<gpu> $PY -m eval.run_culane --list data/raw/culane/list/test_split/test3_shadow.txt --split shadow_full --method raw
CUDA_VISIBLE_DEVICES=<gpu> $PY -m eval.run_culane --list data/raw/culane/list/test_split/test0_normal.txt --split normal_full --method raw
```

BDD100K check and YOLOP on the original clear+daytime val images (writes `results/yolop.csv`):
```
$PY data/verify_bdd.py --open_n 300
CUDA_VISIBLE_DEVICES=<gpu> $PY -m eval.run_yolop --stems data/lists/bdd_val_clearday_1764.txt --images data/raw/bdd100k/dronefreak_BDD100K/data/images_100k/100k/val --method original --split val_clearday_1764
```
