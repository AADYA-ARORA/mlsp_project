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
_pending_

### YOLOP: synthetic test
| Method | Split | Images | Drivable mIoU (%) | Vehicle mAP@0.5 (%) | Recall@0.25 (%) | Missed-in-shadow (%) | Phantoms / 100 img |
|---|---|---|---|---|---|---|---|
| original | val_clearday_1764 | 1764 | 91.55 | 76.84 | 73.44 | – | – |

YOLOP End-to-end, vehicles = car/bus/truck/train. mAP at conf 0.001 / NMS 0.6; recall, missed and phantoms at conf 0.25 / NMS 0.45. `val_clearday_1764` = all clear+daytime BDD100K val images (S2 reference).

### CULane lane F1
| Method | Split | Images | Precision | Recall | F1 (%) |
|---|---|---|---|---|---|
| raw | shadow_full | 930 | 0.773 | 0.729 | 75.08 |
| raw | normal_full | 9621 | 0.929 | 0.923 | 92.60 |

UFLDv2 CULane ResNet-34, no TTA, Python CULane F1 (30-px lanes, IoU 0.5). `*_full` = the complete official category list (S2 reference).

### Ablations and robustness
_pending_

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
