# Fourier-Domain Shadow Removal for Driving Scenes (Team OSR)

Course project for EN.520.612 Machine Learning for Signal Processing (Johns Hopkins).

**Team:** Aadya Arora, Susim Roy, Suchir Kohli, Guoshan Wang

## Question

Does Fourier-domain shadow removal reduce driving-perception errors (phantom obstacles, missed vehicles, lost lanes) without harming images that have no shadows?

Hard shadows on the road confuse perception models: a dark tree canopy can look like an obstacle, and a lane marking under an overpass can disappear. A shadow is mostly a smooth, local, multiplicative change in brightness and colour, which shows up as structured changes in the local Fourier amplitude and phase. We test whether a small network that edits windowed Fourier coefficients, guided by a shadow mask, removes shadows better than spatial-only or classical alternatives, and whether that helps downstream lane detection (UFLDv2) and drivable-area / vehicle detection (YOLOP).

---

## Method

### Data
- **BDD100K val:** the 1,764 images labelled clear + daytime, minus images with too little visible road (drivable area < 1% of the frame) or no valid place to put a shadow. The original proposal removed 71 (leaving 1,693); our regenerated build with the same rule removes 84, leaving **1,680**.
- **Split by image:** 1,198 train (4 random 192×192 crops each, cut after splitting), 194 val, 288 test, all at 640×360. The split files and seeds are fixed and committed under `data/splits/` (`manifest.json` has the regenerated counts).
- **Synthetic shadows** in linear RGB: `I_c' = I_c · (1 − M(1 − k_c))`, where M is a soft mask in [0,1], k ∈ [0.3, 0.6] and the blue channel gets up to +0.1 (skylight). Three shadow types: tree canopy, vehicle, pole/overpass, placed near the road. The target is the unmodified image.
- **Training shadows v2 (training data only):** a second renderer (`data/shadows_v2.py`) with soft penumbras (sharp and wide blur blended along a random ramp), a wider darkness range k ∈ [0.15, 0.7] (blue up to +0.15), shadows anchored on vehicles and lane markings, and sometimes two overlapping shadows. Final models train on the original crops plus 4,788 v2 crops of the same 1,198 training images; val and test never change.
- **Hard-shadow test (extra setting, added after the progress report):** the same 288 test images with darker shadows, k ∈ [0.15, 0.4], rendered once with a new fixed seed (`data/build_hard.py`, `data/splits/render_test_hard.jsonl`); a matching `val_hard` set is used only for selection.
- **Real shadows:** 300 images each from CULane's official **shadow** and **normal** test splits, drawn with a fixed seed (`data/splits/culane_{shadow,normal}_300.txt`). The normal split is the do-no-harm control.

### Model (A3)
- Small U-Net, about 1.86M parameters. Encoder 24/48/96, bottleneck 192, decoder 96/48/24; stride-2 conv down, bilinear up. Input = image + mask; output = an RGB correction added to the input.
- Each block has a spatial branch (two 3×3 convs) and a frequency branch: non-overlapping 32×32 windows → `rfft2` per channel → `F' = F · exp(f_A + i·g_P)`, where f_A and g_P are small 1×1-conv nets that also see the resized mask, bounded to ±3 and ±π/4, with zero-initialised last layers → `irfft2`. The two branches are concatenated, mixed by a 1×1 conv and added back as a residual.
- Loss: `L1(Ŷ,C) + 0.05·L1(|FŶ|,|FC|) + 0.01·mean(1 − cos Δφ) + 0.1·(1 − SSIM)`.
- Progress-report setting (round 1, kept as an ablation): AdamW, cosine decay, batch 8, 4,800 iterations; learning rate chosen on val from {1e-4, 2e-4, 4e-4} for each variant.
- Final setting (round 2, chosen on val): 50,000 iterations, lr 4e-4, gradient-norm clipping 1.0 and a 1,000-iteration linear warm-up before the cosine decay, original + v2 training shadows, 3 seeds per variant. Validation curves show a plateau followed by a sudden jump (`results/figures/convergence.png`); without clipping the jump comes at a seed-dependent time, which caused the large seed spread at 20k iterations in round 1.
- Tried and not adopted (val results in `results/val_table.md`): a multiplicative linear-RGB gain output head, a larger model (Ours-L, about 4.1M parameters), v2 training shadows alone.

### Masks for real images
- **Brightness rule** (`eval/shadow_mask.py`, round 1).
- **SILT** (ICCV 2023), a pretrained shadow detector (PVTv2-B5, trained on SBU), `eval/silt_wrapper.py`; rows above the road region are cleared.
- **Mask-robust training** (`osr/maskaug.py`): during training the input mask is eroded / dilated / blurred / corrupted with noise blobs, or replaced by the brightness-rule mask of the same crop, while the loss still uses the clean target.
- **Joint model** (`osr/model.py: JointNet`): a 0.63M-parameter U-Net predicts the shadow mask from the image (BCE + Dice to the rendered mask), and the removal network uses that mask, so no external mask is needed.
- Real-image options are compared on CULane *dev* frames that are not in the 300-frame test lists (`data/splits/culane_{shadow,normal}_dev.txt`).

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
- **CULane (UFLDv2, estimated masks):** standard lane F1 (30-px lanes, IoU 0.5), raw vs every method, shadow and normal splits. Masks come from a brightness rule (`eval/shadow_mask.py`); methods run at half resolution and their correction is upsampled onto the full frame.
- **Controlled CULane test (exact masks):** our renderer applied to the CULane normal subset (road = area between the outer ground-truth lanes), so that mask quality and removal quality can be told apart.
- **Hard-shadow test** (extra setting): image quality and YOLOP on `test_hard`.
- **Ablations:** window size (16 / 32 / 64 / global), 50%-overlap windows, 20k-iteration training, mask perturbations (erode / dilate / noisy / estimated), held-out shadow type, runtime.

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
demo/        live demo app (Gradio), see demo/README.md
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

### Final models (round 2)
| Method | Seeds | PSNR in (dB) | SSIM in | PSNR all (dB) | Hard test: PSNR in (dB) | Estimated mask: PSNR in (dB) |
|---|---|---|---|---|---|---|
| B0 no removal | 1 | 19.70 | 0.8611 | 33.34 | 15.98 | – |
| B1 relighting | 1 | 29.97 | 0.9628 | 43.02 | 26.77 | 20.37 |
| B2 FDA swap | 1 | 18.88 | 0.7104 | 32.26 | 18.43 | – |
| B3 ShadowFormer | 1 | 29.24 | 0.9568 | 37.37 | 27.81 | 21.02 |
| A1 spatial only | 3 | 41.31 ± 0.05 | 0.9967 ± 0.0001 | 54.87 ± 0.06 | 37.70 ± 0.07 | – |
| A3 amplitude + phase | 3 | 42.23 ± 0.39 | 0.9971 ± 0.0001 | 55.76 ± 0.39 | 39.00 ± 0.64 | – |
| **Ours** = A2 amplitude only | 3 | 42.44 ± 0.17 | 0.9971 ± 0.0000 | 55.96 ± 0.15 | 39.09 ± 0.16 | 22.36 ± 0.06 |
| Ours, mask-robust training | 1 | 38.44 | 0.9930 | 41.81 | 33.14 | 33.27 |
| Ours, joint mask (own mask) | 1 | 36.48 | 0.9899 | 48.71 | 31.97 | 36.48 |
| A1, v1 data only | 3 | 40.61 ± 0.16 | 0.9965 ± 0.0001 | 54.19 ± 0.17 | 31.99 ± 0.06 | – |
| A2, v1 data only | 3 | **42.47 ± 0.46** | 0.9972 ± 0.0002 | 55.98 ± 0.47 | 33.40 ± 0.31 | – |
| A3, v1 data only | 3 | 41.19 ± 0.88 | 0.9967 ± 0.0006 | 54.76 ± 0.87 | 32.76 ± 0.57 | – |

Final setting: 50k iterations, clip 1.0 + 1k warm-up, lr 4e-4, original + v2 training shadows ("v1 data only" rows: same recipe without v2 shadows). Ours = A2, chosen on val before any test run (results/final_selection.md). Synthetic test set (288 images), exact masks unless stated. **Hard test** = the same images with darker shadows (k 0.15-0.4), an extra setting added after the progress report. **Estimated mask** = the brightness-rule mask instead of the true one. The joint model ignores the given mask.

Paired bootstrap (1,000 resamples over test images; learned models averaged over seeds per image):

| Comparison | Split | Metric | Mean difference | 95% CI | Fraction of resamples <= 0 |
|---|---|---|---|---|---|
| A3 − A1 | test | psnr_in | -0.026 | [-0.093, +0.036] | 0.798 |
| A3 − A1 | test | ssim_in | -0.0004 | [-0.0006, -0.0003] | 1.000 |
| A3 − A2 | test | psnr_in | -0.013 | [-0.054, +0.032] | 0.712 |
| A3 − A2 | test | ssim_in | -0.0004 | [-0.0006, -0.0003] | 1.000 |
| A3 − B1 | test | psnr_in | +2.591 | [+1.730, +3.397] | 0.000 |
| A3 − B1 | test | ssim_in | +0.0192 | [+0.0153, +0.0228] | 0.000 |
| A3 − B3 | test | psnr_in | +3.321 | [+2.650, +4.094] | 0.000 |
| A3 − B3 | test | ssim_in | +0.0252 | [+0.0221, +0.0283] | 0.000 |
| A3long − A1long | test | psnr_in | +1.028 | [+0.746, +1.317] | 0.000 |
| A3long − A1long | test | ssim_in | +0.0005 | [+0.0001, +0.0008] | 0.002 |
| A2long − A1long | test | psnr_in | +1.583 | [+1.259, +1.905] | 0.000 |
| A2long − A1long | test | ssim_in | +0.0015 | [+0.0012, +0.0018] | 0.000 |
| A3long − A2long | test | psnr_in | -0.555 | [-0.804, -0.301] | 1.000 |
| A3long − A2long | test | ssim_in | -0.0010 | [-0.0013, -0.0007] | 1.000 |
| A2conv − B1 | test | psnr_in | +12.468 | [+11.631, +13.231] | 0.000 |
| A2conv − B1 | test | ssim_in | +0.0343 | [+0.0300, +0.0387] | 0.000 |
| A2conv − B3 | test | psnr_in | +13.198 | [+12.615, +13.720] | 0.000 |
| A2conv − B3 | test | ssim_in | +0.0404 | [+0.0374, +0.0436] | 0.000 |
| A2conv − A1conv | test | psnr_in | +1.129 | [+0.790, +1.472] | 0.000 |
| A2conv − A1conv | test | ssim_in | +0.0004 | [+0.0002, +0.0006] | 0.000 |
| A2conv − A3conv | test | psnr_in | +0.211 | [-0.025, +0.433] | 0.040 |
| A2conv − A3conv | test | ssim_in | +0.0000 | [-0.0001, +0.0001] | 0.416 |
| A3conv − A1conv | test | psnr_in | +0.917 | [+0.585, +1.222] | 0.000 |
| A3conv − A1conv | test | ssim_in | +0.0004 | [+0.0002, +0.0006] | 0.000 |
| A2conv − A2 | test | psnr_in | +9.864 | [+9.176, +10.499] | 0.000 |
| A2conv − A2 | test | ssim_in | +0.0147 | [+0.0131, +0.0165] | 0.000 |
| A2conv − B1 | test_hard | psnr_in | +12.325 | [+11.631, +13.024] | 0.000 |
| A2conv − B1 | test_hard | ssim_in | +0.0837 | [+0.0749, +0.0926] | 0.000 |
| A2conv − B3 | test_hard | psnr_in | +11.281 | [+10.725, +11.827] | 0.000 |
| A2conv − B3 | test_hard | ssim_in | +0.0507 | [+0.0474, +0.0544] | 0.000 |
| A2conv − A1conv | test_hard | psnr_in | +1.392 | [+0.973, +1.816] | 0.000 |
| A2conv − A1conv | test_hard | ssim_in | +0.0010 | [+0.0004, +0.0017] | 0.000 |
| A2conv − A3conv | test_hard | psnr_in | +0.091 | [-0.153, +0.315] | 0.241 |
| A2conv − A3conv | test_hard | ssim_in | +0.0001 | [-0.0002, +0.0004] | 0.239 |

### Model selection (validation)
| Run group | Seeds | Val PSNR in (dB) |
|---|---|---|
| R2v12c_A1_50k_lr4e-4 | 3 | 41.14 ± 0.13 |
| R2v12c_A2_50k_lr4e-4 | 3 | 42.34 ± 0.12 |
| R2v12c_A3_50k_lr4e-4 | 3 | 41.86 ± 0.16 |
| R2clip_A1_50k_lr4e-4 | 3 | 40.43 ± 0.24 |
| R2clip_A2_50k_lr4e-4 | 3 | 42.30 ± 0.55 |
| R2clip_A3_50k_lr4e-4 | 3 | 41.47 ± 0.53 |
| R2augv12c_A2_50k_lr4e-4 | 1 | 38.35 |
| R2jointv12c_A2_50k_lr4e-4 | 1 | 36.06 |

Ours = A2 (highest 3-seed val mean); for real CULane frames: mask-robust Ours + SILT mask (best CULane dev F1 under the do-no-harm guard). Full validation tables, every tried modification and the rules: `results/final_selection.md` and `results/val_table.md`.

### Image quality: synthetic test (round 1, progress-report setting)
| Method | Seeds | PSNR in (dB) | PSNR all (dB) | PSNR out (dB) | SSIM in | RMSE in (0-255) |
|---|---|---|---|---|---|---|
| B0 | 1 | 19.70 | 33.34 | 50.07 | 0.8611 | 28.57 |
| B1 | 1 | 29.97 | 43.02 | 56.05 | 0.9628 | 10.66 |
| B2 | 1 | 18.88 | 32.26 | 45.02 | 0.7104 | 33.79 |
| B3 | 1 | 29.24 | 37.37 | 39.54 | 0.9568 | 9.47 |
| A1 | 3 | **32.59 ± 0.11** | 46.16 ± 0.09 | 62.59 ± 0.17 | 0.9824 ± 0.0006 | 7.19 ± 0.03 |
| A2 | 3 | 32.58 ± 0.20 | 46.16 ± 0.19 | 62.54 ± 0.09 | 0.9824 ± 0.0009 | 7.14 ± 0.12 |
| A3 | 3 | 32.56 ± 0.16 | 46.13 ± 0.15 | 62.35 ± 0.13 | 0.9820 ± 0.0009 | 7.17 ± 0.08 |

Progress-report setting: 4,800 iterations, no clipping, original training shadows. Synthetic test set (288 images, 640x360), exact masks. Learned models: mean ± std over seeds. in/out = pixels with mask >= 0.5 / < 0.5.

### YOLOP: synthetic test and hard test
| Split | Method | Runs | Images | Drivable mIoU (%) | Vehicle mAP@0.5 (%) | Recall@0.25 (%) | Missed-in-shadow (%) | Phantoms / 100 img |
|---|---|---|---|---|---|---|---|---|
| synth_test | original | 1 | 288 | 91.19 | 76.26 | 72.98 | 19.13 | 3.12 |
| synth_test | shadowed | 1 | 288 | 90.85 | 76.33 | 73.10 | 20.87 | 2.78 |
| synth_test | B1 | 1 | 288 | 91.11 | 76.27 | 72.92 | 19.13 | 3.12 |
| synth_test | B2 | 1 | 288 | 88.50 | 74.99 | 71.54 | 47.83 | 1.39 |
| synth_test | B3 | 1 | 288 | 91.10 | 75.97 | 72.84 | 20.87 | 3.82 |
| synth_test | A1 | 3 | 288 | 91.18 ± 0.01 | 76.30 ± 0.02 | 72.95 ± 0.06 | 19.71 ± 0.50 | 3.24 ± 0.20 |
| synth_test | A2 | 3 | 288 | 91.18 ± 0.00 | 76.25 ± 0.01 | 72.91 ± 0.03 | 20.00 ± 0.00 | 2.89 ± 0.20 |
| synth_test | A3 | 3 | 288 | 91.18 ± 0.00 | 76.29 ± 0.05 | 72.97 ± 0.02 | 19.71 ± 1.00 | 3.01 ± 0.40 |
| synth_test | A1conv | 3 | 288 | 91.20 ± 0.00 | 76.30 ± 0.02 | 72.96 ± 0.04 | 19.13 ± 0.00 | 3.47 ± 0.00 |
| synth_test | A2conv | 3 | 288 | 91.19 ± 0.00 | 76.29 ± 0.02 | 73.05 ± 0.02 | 19.13 ± 0.00 | 3.47 ± 0.00 |
| synth_test | A3conv | 3 | 288 | 91.20 ± 0.00 | 76.29 ± 0.02 | 73.02 ± 0.02 | 19.13 ± 0.00 | 3.36 ± 0.20 |
| synth_test | robust | 1 | 288 | 91.12 | 76.33 | 72.92 | 19.13 | 3.12 |
| synth_test | joint | 1 | 288 | 91.17 | 76.27 | 72.98 | 19.13 | 2.78 |
| synth_test | A1long | 3 | 288 | 91.18 ± 0.01 | 76.31 ± 0.01 | 73.02 ± 0.07 | 19.13 ± 0.00 | 3.36 ± 0.20 |
| synth_test | A2long | 3 | 288 | 91.18 ± 0.00 | 76.29 ± 0.02 | 73.01 ± 0.10 | 19.42 ± 0.50 | 3.01 ± 0.20 |
| synth_test | A3long | 3 | 288 | 91.19 ± 0.01 | 76.27 ± 0.04 | 73.06 ± 0.07 | 19.13 ± 0.00 | 3.36 ± 0.40 |
| synth_test_hard | original | 1 | 288 | 91.19 | 76.26 | 72.98 | 18.67 | 5.21 |
| synth_test_hard | shadowed | 1 | 288 | 89.76 | 76.36 | 72.78 | 20.00 | 5.56 |
| synth_test_hard | B0 | 1 | 288 | 89.76 | 76.36 | 72.78 | 20.00 | 5.56 |
| synth_test_hard | B1 | 1 | 288 | 91.05 | 76.39 | 73.07 | 20.00 | 5.90 |
| synth_test_hard | B2 | 1 | 288 | 88.26 | 74.36 | 70.35 | 62.00 | 3.82 |
| synth_test_hard | B3 | 1 | 288 | 91.05 | 76.15 | 72.75 | 22.00 | 5.21 |
| synth_test_hard | A1conv | 3 | 288 | 91.18 ± 0.01 | 76.26 ± 0.02 | 72.92 ± 0.07 | 20.22 ± 0.39 | 4.75 ± 0.53 |
| synth_test_hard | A2conv | 3 | 288 | 91.18 ± 0.01 | 76.25 ± 0.03 | 72.95 ± 0.05 | 18.89 ± 0.38 | 4.75 ± 0.20 |
| synth_test_hard | A3conv | 3 | 288 | 91.18 ± 0.00 | 76.25 ± 0.05 | 72.92 ± 0.05 | 19.33 ± 0.00 | 4.75 ± 0.20 |
| synth_test_hard | robust | 1 | 288 | 91.11 | 76.23 | 72.64 | 19.33 | 4.86 |
| synth_test_hard | joint | 1 | 288 | 91.13 | 76.28 | 72.87 | 20.67 | 4.86 |
| val_clearday_1764 | original | 1 | 1764 | 91.55 | 76.84 | 73.44 | – | – |

YOLOP End-to-end, vehicles = car/bus/truck/train. mAP at conf 0.001 / NMS 0.6; recall, missed and phantoms at conf 0.25 / NMS 0.45. `synth_test` = our synthetic test set (original = clean, shadowed = input); `synth_test_hard` = hard-shadow test (extra setting added after the progress report); `val_clearday_1764` = all clear+daytime BDD100K val images (S2 reference).

### CULane lane F1
| Split | Method | Runs | Images | Precision | Recall | F1 (%) | ΔF1 vs raw |
|---|---|---|---|---|---|---|---|
| shadow_300 | raw | 1 | 300 | 0.752 | 0.708 | 72.94 |  |
| shadow_300 | B1 | 1 | 300 | 0.705 | 0.643 | 67.27 | -5.67 |
| shadow_300 | B2 | 1 | 300 | 0.700 | 0.637 | 66.70 | -6.24 |
| shadow_300 | B3 | 1 | 300 | 0.717 | 0.661 | 68.77 | -4.17 |
| shadow_300 | A1 | 3 | 300 | 0.738 ± 0.002 | 0.688 ± 0.001 | 71.18 ± 0.14 | -1.76 |
| shadow_300 | A2 | 3 | 300 | 0.735 ± 0.004 | 0.685 ± 0.003 | 70.93 ± 0.31 | -2.01 |
| shadow_300 | A3 | 3 | 300 | 0.736 ± 0.000 | 0.685 ± 0.001 | 70.95 ± 0.08 | -1.99 |
| shadow_300 | A1conv | 3 | 300 | 0.747 ± 0.001 | 0.695 ± 0.002 | 72.01 ± 0.15 | -0.93 |
| shadow_300 | A2conv | 3 | 300 | 0.750 ± 0.002 | 0.699 ± 0.003 | 72.35 ± 0.22 | -0.59 |
| shadow_300 | A3conv | 3 | 300 | 0.748 ± 0.001 | 0.697 ± 0.002 | 72.15 ± 0.17 | -0.79 |
| shadow_300 | robust | 1 | 300 | 0.743 | 0.688 | 71.42 | -1.52 |
| shadow_300 | A1long | 3 | 300 | 0.739 ± 0.003 | 0.688 ± 0.002 | 71.26 ± 0.27 | -1.68 |
| shadow_300 | A2long | 3 | 300 | 0.743 ± 0.002 | 0.690 ± 0.002 | 71.56 ± 0.17 | -1.38 |
| shadow_300 | A3long | 3 | 300 | 0.739 ± 0.008 | 0.689 ± 0.008 | 71.35 ± 0.79 | -1.59 |
| shadow_300 | A3yx | 1 | 300 | 0.735 | 0.685 | 70.92 | -2.02 |
| shadow_300 | B1_silt | 1 | 300 | 0.729 | 0.668 | 69.71 | -3.23 |
| shadow_300 | B1yx | 1 | 300 | 0.715 | 0.665 | 68.91 | -4.03 |
| shadow_300 | B3_silt | 1 | 300 | 0.737 | 0.657 | 69.49 | -3.45 |
| shadow_300 | joint_self | 1 | 300 | 0.747 | 0.697 | 72.11 | -0.83 |
| shadow_300 | robust_silt | 1 | 300 | 0.737 | 0.679 | 70.68 | -2.26 |
| normal_300 | raw | 1 | 300 | 0.926 | 0.927 | 92.61 |  |
| normal_300 | B1 | 1 | 300 | 0.925 | 0.925 | 92.46 | -0.15 |
| normal_300 | B2 | 1 | 300 | 0.924 | 0.921 | 92.25 | -0.37 |
| normal_300 | B3 | 1 | 300 | 0.932 | 0.933 | 93.21 | +0.60 |
| normal_300 | A1 | 3 | 300 | 0.928 ± 0.001 | 0.929 ± 0.001 | 92.81 ± 0.10 | +0.20 |
| normal_300 | A2 | 3 | 300 | 0.926 ± 0.002 | 0.926 ± 0.002 | 92.61 ± 0.18 | -0.00 |
| normal_300 | A3 | 3 | 300 | 0.927 ± 0.002 | 0.928 ± 0.002 | 92.75 ± 0.15 | +0.13 |
| normal_300 | A1conv | 3 | 300 | 0.928 ± 0.001 | 0.929 ± 0.001 | 92.84 ± 0.06 | +0.23 |
| normal_300 | A2conv | 3 | 300 | 0.927 ± 0.001 | 0.928 ± 0.001 | 92.75 ± 0.06 | +0.13 |
| normal_300 | A3conv | 3 | 300 | 0.926 ± 0.001 | 0.927 ± 0.001 | 92.65 ± 0.06 | +0.03 |
| normal_300 | robust | 1 | 300 | 0.927 | 0.928 | 92.71 | +0.10 |
| normal_300 | A1long | 3 | 300 | 0.927 ± 0.001 | 0.929 ± 0.001 | 92.78 ± 0.10 | +0.17 |
| normal_300 | A2long | 3 | 300 | 0.925 ± 0.001 | 0.927 ± 0.001 | 92.63 ± 0.06 | +0.02 |
| normal_300 | A3long | 3 | 300 | 0.927 ± 0.001 | 0.929 ± 0.001 | 92.83 ± 0.06 | +0.22 |
| normal_300 | A3yx | 1 | 300 | 0.925 | 0.926 | 92.51 | -0.10 |
| normal_300 | B1_silt | 1 | 300 | 0.927 | 0.928 | 92.71 | +0.10 |
| normal_300 | B1yx | 1 | 300 | 0.928 | 0.928 | 92.76 | +0.14 |
| normal_300 | B3_silt | 1 | 300 | 0.924 | 0.924 | 92.36 | -0.25 |
| normal_300 | joint_self | 1 | 300 | 0.928 | 0.927 | 92.70 | +0.09 |
| normal_300 | robust_silt | 1 | 300 | 0.930 | 0.930 | 92.96 | +0.34 |
| csynth | shadowed | 1 | 300 | 0.918 | 0.919 | 91.82 | -0.79 |
| csynth | raw | 1 | 300 | 0.926 | 0.927 | 92.61 |  |
| csynth | csyn_A1 | 3 | 300 | 0.923 ± 0.001 | 0.924 ± 0.001 | 92.35 ± 0.06 | -0.26 |
| csynth | csyn_A1conv | 3 | 300 | 0.928 ± 0.001 | 0.929 ± 0.001 | 92.86 ± 0.05 | +0.25 |
| csynth | csyn_A1long | 3 | 300 | 0.924 ± 0.001 | 0.925 ± 0.001 | 92.46 ± 0.10 | -0.15 |
| csynth | csyn_A2 | 3 | 300 | 0.924 ± 0.002 | 0.925 ± 0.002 | 92.48 ± 0.15 | -0.13 |
| csynth | csyn_A2conv | 3 | 300 | 0.926 ± 0.002 | 0.926 ± 0.001 | 92.60 ± 0.14 | -0.02 |
| csynth | csyn_A2long | 3 | 300 | 0.924 ± 0.001 | 0.925 ± 0.002 | 92.47 ± 0.13 | -0.15 |
| csynth | csyn_A3 | 3 | 300 | 0.924 ± 0.001 | 0.925 ± 0.001 | 92.48 ± 0.06 | -0.13 |
| csynth | csyn_A3conv | 3 | 300 | 0.926 ± 0.001 | 0.927 ± 0.001 | 92.66 ± 0.05 | +0.05 |
| csynth | csyn_A3long | 3 | 300 | 0.925 ± 0.003 | 0.927 ± 0.003 | 92.58 ± 0.27 | -0.03 |
| csynth | csyn_B1 | 1 | 300 | 0.921 | 0.920 | 92.01 | -0.60 |
| csynth | csyn_B2 | 1 | 300 | 0.912 | 0.911 | 91.12 | -1.50 |
| csynth | csyn_B3 | 1 | 300 | 0.926 | 0.925 | 92.55 | -0.06 |
| csynth | csyn_joint | 1 | 300 | 0.923 | 0.924 | 92.31 | -0.30 |
| csynth | csyn_robust | 1 | 300 | 0.926 | 0.927 | 92.61 | +0.00 |
| shadow_dev | raw | 1 | 630 | 0.783 | 0.740 | 76.09 |  |
| shadow_dev | dev_A2augc20k_est | 1 | 630 | 0.782 | 0.720 | 74.99 | -1.10 |
| shadow_dev | dev_A2augc20k_silt | 1 | 630 | 0.786 | 0.726 | 75.48 | -0.61 |
| shadow_dev | dev_A2clip20k_det | 1 | 630 | 0.777 | 0.718 | 74.61 | -1.48 |
| shadow_dev | dev_A2clip20k_est | 1 | 630 | 0.778 | 0.723 | 74.95 | -1.13 |
| shadow_dev | dev_A2clip20k_silt | 1 | 630 | 0.779 | 0.724 | 75.04 | -1.05 |
| shadow_dev | dev_A2long_s1_est | 1 | 630 | 0.777 | 0.723 | 74.88 | -1.21 |
| shadow_dev | dev_A2long_s1_silt | 1 | 630 | 0.778 | 0.723 | 74.94 | -1.15 |
| shadow_dev | dev_B1_det | 1 | 630 | 0.764 | 0.696 | 72.84 | -3.25 |
| shadow_dev | dev_B1_est | 1 | 630 | 0.755 | 0.692 | 72.23 | -3.86 |
| shadow_dev | dev_B1_silt | 1 | 630 | 0.759 | 0.700 | 72.85 | -3.23 |
| shadow_dev | dev_final_A1conv_est | 1 | 630 | 0.788 | 0.733 | 75.95 | -0.13 |
| shadow_dev | dev_final_A1conv_silt | 1 | 630 | 0.782 | 0.728 | 75.44 | -0.64 |
| shadow_dev | dev_final_A2conv_det:R2jointv12c_A2_50k_lr4e-4 | 1 | 630 | 0.785 | 0.725 | 75.37 | -0.71 |
| shadow_dev | dev_final_A2conv_est | 1 | 630 | 0.782 | 0.726 | 75.31 | -0.78 |
| shadow_dev | dev_final_A2conv_silt | 1 | 630 | 0.786 | 0.731 | 75.75 | -0.34 |
| shadow_dev | dev_final_A3conv_est | 1 | 630 | 0.784 | 0.727 | 75.44 | -0.65 |
| shadow_dev | dev_final_A3conv_silt | 1 | 630 | 0.780 | 0.725 | 75.13 | -0.95 |
| shadow_dev | dev_final_joint_self | 1 | 630 | 0.791 | 0.731 | 75.98 | -0.10 |
| shadow_dev | dev_final_robust_det:R2jointv12c_A2_50k_lr4e-4 | 1 | 630 | 0.794 | 0.736 | 76.35 | +0.26 |
| shadow_dev | dev_final_robust_est | 1 | 630 | 0.786 | 0.729 | 75.67 | -0.42 |
| shadow_dev | dev_final_robust_silt | 1 | 630 | 0.790 | 0.733 | 76.06 | -0.03 |
| shadow_dev | dev_joint20k_self | 1 | 630 | 0.783 | 0.730 | 75.60 | -0.49 |
| normal_dev | raw | 1 | 300 | 0.934 | 0.914 | 92.35 |  |
| normal_dev | dev_A2augc20k_est | 1 | 300 | 0.931 | 0.911 | 92.06 | -0.29 |
| normal_dev | dev_A2augc20k_silt | 1 | 300 | 0.932 | 0.914 | 92.26 | -0.09 |
| normal_dev | dev_A2clip20k_det | 1 | 300 | 0.938 | 0.916 | 92.69 | +0.33 |
| normal_dev | dev_A2clip20k_est | 1 | 300 | 0.936 | 0.916 | 92.55 | +0.20 |
| normal_dev | dev_A2clip20k_silt | 1 | 300 | 0.938 | 0.917 | 92.74 | +0.39 |
| normal_dev | dev_A2long_s1_est | 1 | 300 | 0.936 | 0.916 | 92.55 | +0.20 |
| normal_dev | dev_A2long_s1_silt | 1 | 300 | 0.938 | 0.917 | 92.74 | +0.39 |
| normal_dev | dev_B1_det | 1 | 300 | 0.929 | 0.904 | 91.64 | -0.71 |
| normal_dev | dev_B1_est | 1 | 300 | 0.927 | 0.907 | 91.67 | -0.69 |
| normal_dev | dev_B1_silt | 1 | 300 | 0.932 | 0.911 | 92.10 | -0.25 |
| normal_dev | dev_final_A1conv_est | 1 | 300 | 0.934 | 0.915 | 92.41 | +0.05 |
| normal_dev | dev_final_A1conv_silt | 1 | 300 | 0.932 | 0.910 | 92.10 | -0.26 |
| normal_dev | dev_final_A2conv_det:R2jointv12c_A2_50k_lr4e-4 | 1 | 300 | 0.933 | 0.913 | 92.25 | -0.10 |
| normal_dev | dev_final_A2conv_est | 1 | 300 | 0.935 | 0.916 | 92.50 | +0.15 |
| normal_dev | dev_final_A2conv_silt | 1 | 300 | 0.935 | 0.914 | 92.40 | +0.05 |
| normal_dev | dev_final_A3conv_est | 1 | 300 | 0.934 | 0.916 | 92.46 | +0.10 |
| normal_dev | dev_final_A3conv_silt | 1 | 300 | 0.933 | 0.912 | 92.25 | -0.11 |
| normal_dev | dev_final_joint_self | 1 | 300 | 0.932 | 0.914 | 92.26 | -0.09 |
| normal_dev | dev_final_robust_det:R2jointv12c_A2_50k_lr4e-4 | 1 | 300 | 0.930 | 0.911 | 92.01 | -0.34 |
| normal_dev | dev_final_robust_est | 1 | 300 | 0.933 | 0.914 | 92.31 | -0.04 |
| normal_dev | dev_final_robust_silt | 1 | 300 | 0.938 | 0.918 | 92.75 | +0.39 |
| normal_dev | dev_joint20k_self | 1 | 300 | 0.941 | 0.920 | 93.08 | +0.73 |
| shadow_full | raw | 1 | 930 | 0.773 | 0.729 | 75.08 |  |
| normal_full | raw | 1 | 9621 | 0.929 | 0.923 | 92.60 |  |
| demo_seq | raw | 1 | 180 | 0.690 | 0.602 | 64.29 |  |
| demo_seq | A3 | 1 | 180 | 0.710 | 0.576 | 63.60 | -0.69 |
| demo_seq | demo_robust_silt | 1 | 180 | 0.693 | 0.572 | 62.68 | -1.62 |

UFLDv2 CULane ResNet-34, no TTA, Python CULane F1 (30-px lanes, IoU 0.5). Methods use estimated masks (eval/shadow_mask.py) at half resolution; the correction is upsampled and added to the full frame. `*_300` = fixed 300-image subsets (seed 300); `*_full` = complete official category lists (S2 reference). `*_silt` / `*_det_*` / `*_self` = SILT masks / joint-detector masks / the joint model's own mask. `csynth` = our shadows on CULane normal frames with exact masks. `*_dev` = selection frames outside the test lists (dev_* methods), used only to choose the real-image setting.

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
| A1long | 3 | 36.73 ± 1.71 | 50.33 ± 1.69 | 0.9930 ± 0.0019 |
| A2long | 3 | 38.31 ± 0.80 | 51.84 ± 0.77 | 0.9945 ± 0.0006 |
| A3 | 3 | 32.56 ± 0.16 | 46.13 ± 0.15 | 0.9820 ± 0.0009 |
| A3long | 3 | 37.76 ± 1.37 | 51.29 ± 1.33 | 0.9935 ± 0.0015 |
| A3ov | 3 | 32.57 ± 0.08 | 46.14 ± 0.08 | 0.9820 ± 0.0008 |
| A3w16 | 3 | 32.58 ± 0.09 | 46.14 ± 0.10 | 0.9818 ± 0.0008 |
| A3w64 | 3 | 32.57 ± 0.14 | 46.12 ± 0.14 | 0.9820 ± 0.0008 |
| A3wglobal | 3 | 32.48 ± 0.15 | 45.99 ± 0.16 | 0.9818 ± 0.0007 |

A3w16 / A3w64 / A3wglobal = A3 with 16 / 64 / global windows (A3 = 32). A3ov = 50%-overlap sqrt-Hann windows. *long = 20,000 iterations (seed 0).

**Mask robustness (synthetic test, PSNR inside the true shadow, dB; the method sees the perturbed mask):**

| Method | exact | dilate3 | dilate7 | dilate15 | erode3 | erode7 | erode15 | estimated | noisy |
|---|---|---|---|---|---|---|---|---|---|
| B1 | 29.97 | 26.99 | 25.39 | 23.41 | 27.78 | 22.80 | 19.83 | 20.37 | 25.21 |
| B3 | 29.24 | 28.44 | 28.00 | 27.47 | 27.92 | 23.84 | 20.77 | 21.02 | 27.17 |
| A1 | 32.59 ± 0.11 | 28.87 ± 0.11 | 28.52 ± 0.11 | 28.66 ± 0.11 | 28.08 ± 0.04 | 23.60 ± 0.02 | 20.72 ± 0.00 | 22.84 ± 0.02 | 27.69 ± 0.05 |
| A3 | 32.56 ± 0.16 | 28.85 ± 0.10 | 28.48 ± 0.13 | 28.63 ± 0.16 | 28.11 ± 0.05 | 23.61 ± 0.02 | 20.72 ± 0.00 | 22.84 ± 0.01 | 27.71 ± 0.04 |
| A2conv | 42.44 ± 0.17 | 28.28 ± 0.38 | 26.38 ± 0.34 | 26.42 ± 0.23 | 24.74 ± 0.05 | 21.93 ± 0.01 | 20.35 ± 0.01 | 22.36 ± 0.06 | 25.58 ± 0.13 |
| robust | 38.44 | 36.52 | 35.93 | 35.77 | 35.03 | 34.86 | 33.90 | 33.27 | 36.50 |
| joint | 36.48 | 36.48 | 36.48 | 36.48 | 36.48 | 36.48 | 36.48 | 36.48 | 36.48 |

**Held-out shadow type (synthetic test images of that type only, PSNR in, dB):**

| Model | Test type | PSNR in (dB) | SSIM in |
|---|---|---|---|
| A1 | pole | 32.05 | 0.9798 |
| A1nopole | pole | 32.16 | 0.9797 |
| A3 | pole | 32.24 | 0.9801 |
| A3nopole | pole | 32.39 | 0.9799 |
| A1 | tree | 32.51 | 0.9854 |
| A1notree | tree | 32.36 | 0.9846 |
| A3 | tree | 32.58 | 0.9850 |
| A3notree | tree | 32.39 | 0.9832 |
| A1 | vehicle | 32.90 | 0.9841 |
| A1novehicle | vehicle | 33.14 | 0.9847 |
| A3 | vehicle | 32.95 | 0.9838 |
| A3novehicle | vehicle | 33.10 | 0.9846 |

`*_no<type>` = trained without that type (held out); A1/A3 = trained on all three types (seed 0).

### Runtime
| Method | Device | Resolution | ms / frame | FPS |
|---|---|---|---|---|
| B1 | CPU (1 process) | 640x360 | 184.9 | 5.4 |
| B2 | CPU (1 process) | 640x360 | 39.5 | 25.3 |
| B3 | NVIDIA RTX A5000 | 640x360 | 85.2 | 11.7 |
| A1 | NVIDIA RTX A5000 | 640x360 | 9.1 | 110.4 |
| A2 | NVIDIA RTX A5000 | 640x360 | 16.3 | 61.2 |
| A3 | NVIDIA RTX A5000 | 640x360 | 16.4 | 61.0 |

Batch 1, median over timed frames after warm-up (scripts/runtime.py). The GPU is shared with other users, so treat these as approximate.

---

### Public shadow-removal benchmarks (extra)
| Dataset | Method | Mask input | Seeds | PSNR | SSIM | LAB err. all | LAB err. shadow | LAB err. non-shadow | PSNR (full res.) |
|---|---|---|---|---|---|---|---|---|---|
| ISTD+ | Input (no removal) | – | – | 20.45 | 0.909 | 8.47 | 38.05 | 2.62 | 20.22 |
| ISTD+ | **Ours** (A2, our recipe) | dataset mask | 2 | 33.63 ± 0.12 | 0.964 ± 0.000 | 3.29 ± 0.04 | 7.11 ± 0.18 | 2.61 ± 0.00 | 31.52 ± 0.10 |
| ISTD+ | StableShadowRemoval (CVPR 2025), reported | none | – | 35.19 | 0.974 | – | – | – | – |
| SRD | Input (no removal) | – | – | 18.28 | 0.846 | 13.49 | 42.12 | 4.62 | 17.97 |
| SRD | **Ours** (A2, our recipe) | mask from image pair | 2 | 30.40 ± 0.02 | 0.929 ± 0.000 | 4.84 ± 0.04 | 8.58 ± 0.14 | 3.76 ± 0.01 | 28.37 ± 0.01 |
| SRD | StableShadowRemoval (CVPR 2025), reported | none | – | 33.63 | 0.968 | – | – | – | – |

Extra experiment, run after the results freeze. Ours is trained on each benchmark's training set with the final recipe (A2, 50k iterations, lr 4e-4, no tuning on these datasets) and tested on its test set. PSNR / SSIM / LAB error at 256x256 (the usual protocol); LAB error = mean absolute error in LAB over the region. Ours needs a shadow mask: ISTD+ provides one; for SRD it is derived from the shadow / shadow-free pair (osr/bench.py; IoU 0.90 against the real masks on ISTD+), so it is close to an oracle mask. StableShadowRemoval uses no mask; its numbers are copied from its README (results/bench_published.csv) and their exact protocol may differ. INS and WSRD+ could not be downloaded.

### Real roads: Ours-mix and the road-only map v2 (extra)
Validation (choose / keep): PSNR inside the shadow (dB), mean ± std over 3 seeds.

| Model | BDD synthetic val | ISTD+ val (held-out scenes) |
|---|---|---|
| Input (no removal) | – | 12.77 |
| **Ours** (A2 50k) | 42.34 ± 0.12 | 19.39 ± 0.47 |
| Ours-mix (+12k iterations on synthetic + ISTD+/SRD) | 40.49 ± 0.21 | 24.16 ± 0.22 |

Ours-mix changes BDD val by -1.85 dB. Rule set before training: keep it only if BDD val drops by less than 1 dB, so Ours-mix is **not kept**. It is still evaluated on real roads below.

Real roads (CULane, UFLDv2 lane F1 %, higher is better):

| Model | Shadow map | Seeds | shadow_300 | Δ vs raw | normal_300 | Δ vs raw |
|---|---|---|---|---|---|---|
| Raw camera frames (no removal) | – | 1 | 72.94 |  | 92.61 |  |
| Old Ours-real: mask-robust model | SILT, whole frame | 1 | 70.68 | -2.26 | 92.96 | +0.34 |
| Old demo: mask-robust model | road-only, road + 6 px | 1 | 70.78 | -2.16 | 92.91 | +0.30 |
| Mask-robust model | road-only v2 | 1 | 70.86 | -2.08 | 92.71 | +0.10 |
| **Ours** (final, A2 50k) | road-only v2 | 1 | 73.18 | +0.24 | 92.51 | -0.10 |
| Ours-mix (not kept, see above) | road-only v2 | 3 | 72.19 ± 0.52 | -0.75 | 92.41 ± 0.00 | -0.20 |

Road-only map v2 (scripts/road_masks.py): SILT x YOLOP drivable area grown 25 px (was 6 px), minus vehicles and the hood, only shadow components > 0.5% of the image. On shadow_300 it keeps 81% of the SILT shadow pixels on the road (old map: 64%, same road area).

Choosing the demo's real-frame model (CULane shadow_dev, 630 frames outside the test lists, lane F1 %): ours_road25_s0 75.76, robust_road25 76.02; raw 76.09.

---

## How to run

```
PY=/mnt/store/aarora24/mlsp_shadow/venv/bin/python
```

Unit tests:
```
$PY -m pytest -q tests
```

1. Dataset (filter, split, render; the split in `data/splits/` is fixed and is reused if present):
```
$PY data/verify_bdd.py --open_n 300
$PY data/build_dataset.py --workers 16
```

2. Step-2 oracle analysis (val):
```
$PY -m osr.oracle
```

3. Training (one YAML per run in `configs/`; resumable from `runs/<name>/last.pt`, skipped if `runs/<name>/DONE` exists):
```
CUDA_VISIBLE_DEVICES=<gpu> bash scripts/train.sh configs/A3_lr4e-4_s0.yaml
CUDA_VISIBLE_DEVICES=<gpu> bash scripts/queue.sh configs/a.yaml configs/b.yaml   # several runs in a row
```

4. Baseline B2 band size on val, then full test evaluation of one method (image quality + YOLOP + CULane):
```
for b in 0.0 0.01 0.02 0.05 0.1; do $PY -m eval.run_synth --method B2 --beta $b --tag B2_b$b --split val --device cpu; done
CUDA_VISIBLE_DEVICES=<gpu> bash scripts/eval_method.sh B1 0 B1
CUDA_VISIBLE_DEVICES=<gpu> bash scripts/eval_method.sh B2 0 B2 0.0
CUDA_VISIBLE_DEVICES=<gpu> bash scripts/eval_method.sh B3 0 B3
CUDA_VISIBLE_DEVICES=<gpu> bash scripts/eval_method.sh A3 0 ckpt runs/A3_lr4e-4_s0/last.pt
```

5. Robustness and controlled tests:
```
CUDA_VISIBLE_DEVICES=<gpu> bash scripts/run_robustness.sh A3 0 ckpt runs/A3_lr4e-4_s0/last.pt   # mask perturbations
$PY -m eval.culane_synth                                                                          # our shadows on CULane normal frames
CUDA_VISIBLE_DEVICES=<gpu> bash scripts/eval_culane_synth.sh ref
CUDA_VISIBLE_DEVICES=<gpu> bash scripts/eval_culane_synth.sh A3 0 ckpt runs/A3_lr4e-4_s0/last.pt
CUDA_VISIBLE_DEVICES=<gpu> bash scripts/eval_s13.sh A3 0 ckpt runs/A3_lr4e-4_s0/last.pt           # mask minus YOLOP vehicles
$PY -m eval.mask_stats
```
All remaining evaluations (seeds, ablations, held-out types) run from one idempotent queue:
```
CUDA_VISIBLE_DEVICES=<gpu> $PY scripts/eval_queue.py --lane 0 --lanes 1
```

6. Statistics, runtime, tables, figures, demo, slides:
```
$PY -m eval.run_bootstrap
CUDA_VISIBLE_DEVICES=<gpu> $PY scripts/runtime.py --beta 0.0 --ckpts A1=runs/A1_lr4e-4_s0/last.pt,A2=runs/A2_lr4e-4_s0/last.pt,A3=runs/A3_lr4e-4_s0/last.pt
$PY scripts/make_tables.py
$PY scripts/figures.py
$PY -m eval.run_culane --list data/lists/demo_seq.txt --split demo_seq --method raw
$PY -m eval.culane_apply --list data/lists/demo_seq.txt --method ckpt --ckpt runs/A3_lr4e-4_s0/last.pt --tag A3_s0
$PY -m eval.run_culane --list data/lists/demo_seq.txt --split demo_seq --method A3_s0 --img_root runs/culane_out/A3_s0 --img_ext png
$PY scripts/demo.py
$PY scripts/make_slides_kit.py
$PY scripts/make_slides.py      # round-1 deck (replaced by scripts/make_slides_v2.py in round 2)
```

### Round 2 (final models)

7. Extra data (training only) and the hard-shadow sets (rendered once, frozen):
```
$PY data/build_train_extra.py --what est_v1 --workers 16   # estimated masks of the training crops (mask-robust training)
$PY data/build_train_extra.py --what v2 --workers 16       # renderer v2 training crops
$PY data/build_hard.py --workers 16                        # val_hard / test_hard (k 0.15-0.4)
```

8. Training (each run: `configs/<name>.yaml`; `scripts/launch_r2.sh` writes the round-2 configs and starts one tmux session per run):
```
CUDA_VISIBLE_DEVICES=<gpu> bash scripts/train.sh configs/R2v12c_A2_50k_lr4e-4_s0.yaml     # Ours (seeds 0-2)
IT=50 SEEDS="0 1 2" NT=c GPUS="0 2" bash scripts/launch_r2.sh A2 v12                         # A1/A2/A3 the same way
CUDA_VISIBLE_DEVICES=<gpu> bash scripts/train.sh configs/R2augv12c_A2_50k_lr4e-4_s0.yaml   # mask-robust
CUDA_VISIBLE_DEVICES=<gpu> bash scripts/train.sh configs/R2jointv12c_A2_50k_lr4e-4_s0.yaml # joint mask
```

9. Selection on validation only (val robustness, CULane dev frames), then freeze:
```
CUDA_VISIBLE_DEVICES=<gpu> bash scripts/val_robust.sh vA2augc20k ckpt runs/R2augc_A2_20k_lr4e-4_s0/last.pt
CUDA_VISIBLE_DEVICES=<gpu> bash scripts/eval_culane_dev.sh final_robust_silt silt ckpt runs/R2augv12c_A2_50k_lr4e-4_s0/last.pt
$PY scripts/val_table.py --select     # results/val_table.md, results/final_selection.{md,json}
```

10. Final test evaluation (refuses to run until `results/final_selection.md` is committed), statistics, tables, figures, demo, deck:
```
CUDA_VISIBLE_DEVICES=<gpu> bash scripts/eval_hard_refs.sh
CUDA_VISIBLE_DEVICES=<gpu> $PY scripts/r8_queue.py --lane 0 --lanes 1
$PY -m eval.run_bootstrap --pairs A2conv:B1,A2conv:B3,A2conv:A1conv,A2conv:A3conv,A3conv:A1conv,A2conv:A2
$PY -m eval.run_bootstrap --split test_hard --pairs A2conv:B1,A2conv:B3,A2conv:A1conv,A2conv:A3conv
$PY scripts/make_tables.py
$PY scripts/figures_v2.py
$PY -m eval.culane_apply --list data/lists/demo_seq.txt --method ckpt --ckpt runs/R2augv12c_A2_50k_lr4e-4_s0/last.pt --mask silt --tag demo_robust_silt_s0
$PY -m eval.run_culane --list data/lists/demo_seq.txt --split demo_seq --method demo_robust_silt_s0 --img_root runs/culane_out/demo_robust_silt_s0 --img_ext png
$PY scripts/demo_v2.py --tag A2conv_s0 --culane_tag demo_robust_silt_s0 --label Ours --culane_label "Ours-real (mask-robust + SILT mask)"
$PY scripts/make_slides_v2.py --png /tmp/slides_png   # results/slides/OSR_final.pptx + .pdf, slide PNGs for checking
```

Reference checks (S2): UFLDv2 on raw CULane and YOLOP on the original clear-day val images:
```
CUDA_VISIBLE_DEVICES=<gpu> $PY -m eval.run_culane --list data/raw/culane/list/test_split/test3_shadow.txt --split shadow_full --method raw
CUDA_VISIBLE_DEVICES=<gpu> $PY -m eval.run_culane --list data/raw/culane/list/test_split/test0_normal.txt --split normal_full --method raw
CUDA_VISIBLE_DEVICES=<gpu> $PY -m eval.run_yolop --stems data/lists/bdd_val_clearday_1764.txt --images data/raw/bdd100k/dronefreak_BDD100K/data/images_100k/100k/val --method original --split val_clearday_1764
```

Public benchmarks (extra): ISTD+ and SRD. Data goes under `$OSR_BENCH/raw` (default `/mnt/store/aarora24/mlsp_shadow/bench/raw`; layouts in `scripts/bench_prep.py`):
```
$PY scripts/bench_prep.py istd_plus srd            # file index + masks derived from the image pair (SRD)
for ds in istd_plus srd; do for s in 0 1; do
  CUDA_VISIBLE_DEVICES=<gpu> bash scripts/train.sh configs/B_${ds}_A2_50k_lr4e-4_s$s.yaml
  CUDA_VISIBLE_DEVICES=<gpu> $PY -m eval.run_bench --ds $ds --method ours --run B_${ds}_A2_50k_lr4e-4_s$s --seed $s
done; $PY -m eval.run_bench --ds $ds --method input; done
$PY scripts/make_tables.py
$PY scripts/make_story_deck.py --png runs/story_preview/deck   # results/slides/OSR_story.pptx + .pdf
```
StableShadowRemoval (B4) on our test sets needs its pretrained checkpoint and a separate environment (`baselines/ssr.py`):
`CUDA_VISIBLE_DEVICES=<gpu> bash scripts/eval_ssr.sh B4istd <checkpoint dir> [culane]`

Real roads (extra): Ours-mix, road-only map v2, CULane re-evaluation, demo frames:
```
$PY scripts/mix_prep.py                                         # ISTD+ val split: training scenes with id % 10 == 0 held out
for s in 0 1 2; do CUDA_VISIBLE_DEVICES=<gpu> bash scripts/train.sh configs/Mix_A2_12k_lr1e-4_s$s.yaml
  CUDA_VISIBLE_DEVICES=<gpu> $PY -m eval.run_bench --ds istd_plus --split val --csv results/mix_val.csv --method ours_mix --run Mix_A2_12k_lr1e-4_s$s --seed $s; done
for l in shadow_300 normal_300 shadow_dev; do CUDA_VISIBLE_DEVICES=<gpu> $PY scripts/road_masks.py --v2 --list data/splits/culane_$l.txt; done
CUDA_VISIBLE_DEVICES=<gpu> $PY scripts/culane_mix.py           # results/culane_mix.csv (all setups)
DEV=1 CUDA_VISIBLE_DEVICES=<gpu> $PY scripts/culane_mix.py ours_road25_s0 robust_road25   # choose the demo's real-frame model
$PY scripts/culane_mix.py coverage                              # results/culane_mask_coverage.csv
$PY scripts/demo_pick_frames.py --tag robust_road25             # results/demo/real_frames.csv
$PY scripts/make_tables.py
```

Story deck (figures, then slides):
```
$PY scripts/story_figures2.py                                  # results/figures/final/
$PY scripts/make_story_deck.py --png runs/story_preview/deck   # results/slides/OSR_story.pptx + .pdf
```

Live demo (one GPU; details and the SSH port-forward in `demo/README.md`):
```
CUDA_VISIBLE_DEVICES=<gpu> /mnt/store/aarora24/mlsp_shadow/venv_demo/bin/python demo/app.py --port 7860
PLAYWRIGHT_BROWSERS_PATH=/mnt/store/aarora24/mlsp_shadow/ms-playwright \
  /mnt/store/aarora24/mlsp_shadow/venv_demo/bin/python scripts/record_live_demo.py   # results/demo/osr_live_demo.mp4
```
