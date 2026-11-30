# Fourier-Domain Shadow Removal for Driving Scenes (Team OSR)

EN.520.612 Machine Learning for Signal Processing: course project
Team: Aadya Arora, Susim Roy, Suchir Kohli, Guoshan Wang

**Question:** Does Fourier-domain shadow removal reduce driving-perception errors without harming images that have no shadows?

**Grading (what every task serves):** quality of the presentation · *complexity* of the project · *accomplishment* of the project · extra point for a demo. The slides are the report.

**Key dates (America/New_York):**
- **Thu 12/3, 23:59: RESULTS FREEZE.** No new experiments after this, only figures, the demo video and cleanup.
- **Fri 12/4 – Sun 12/6:** humans build and rehearse the slides from `results/SLIDES_KIT.md`.
- **Sun 12/6 night:** submit. (Official deadline Mon 12/7 12:00 noon; any change after the deadline = 0.)

---

## STATUS (the agent keeps this section up to date)

Last updated: 2026-11-29 21:24 ET

| ID | Task | Phase | Tier | Status | Output |
|----|------|-------|------|--------|--------|
| S0 | Environment, data paths, existing code moved into repo, split + param-count checks | 0 | 1 | RUNNING (env + all data/weights downloaded and verified; BLOCKED on EXISTING_CODE for code move, split and param checks) | Setup block, `data/verify_bdd.py` |
| S1 | Evaluation harness (image metrics, YOLOP, UFLDv2/CULane) with unit tests | 0 | 1 | RUNNING (metrics, 15 tests, YOLOP + UFLDv2 wrappers, CULane runner done; BDD/YOLOP runner waits on the split files) | `eval/`, `tests/` |
| S2 | Reference numbers + sanity checks (YOLOP on original, UFLDv2 on raw CULane, B0) | 0 | 1 | RUNNING (YOLOP: mIoU 91.55 / mAP 76.84 vs paper 91.5 / 76.5 PASS; CULane shadow 75.08 / normal 92.60 vs 75.3 / 92.5 PASS; B0 19.3 dB check needs EXISTING_CODE) | `results/yolop.csv`, `results/culane_f1.csv` |
| S3 | Baselines B0, B1, B2 (B2 band size tuned on val) | 1 | 1 | RUNNING (code + toy tests done; runs need split files) | `baselines/classical.py` |
| S4 | Baseline B3: pretrained ShadowFormer | 1 | 1 | RUNNING (ISTD+ weights loaded strictly, wrapper smoke-tested; runs need split files) | `baselines/shadowformer.py` |
| S5 | Small val sweep (learning rate) shared by A1/A2/A3, then 3 seeds each at 4,800 iters | 1 | 1 | TODO | |
| S6 | Image-quality table (synthetic test) + paired bootstrap CIs | 2 | 1 | TODO | |
| S7 | YOLOP table (synthetic test): original / shadowed / each method | 2 | 1 | TODO | |
| S8 | CULane lane F1: shadow + normal splits, raw vs each method | 2 | 1 | TODO | |
| S9 | Qualitative figure + failure-case figure | 2 | 1 | TODO | |
| S10 | Window-size ablation for A3 (16 / 32 / 64 / global) vs the Step-2 analysis | 3 | 2 | TODO | |
| S11 | Mask-robustness test: eroded / dilated / noisy / estimated masks on synthetic test | 3 | 2 | TODO | |
| S12 | Held-out shadow type: train on 2 types, test on the 3rd | 3 | 2 | TODO | |
| S13 | Better real-image masks for CULane (pretrained shadow detector, or brightness mask minus YOLOP vehicles) | 3 | 2 | TODO | |
| S14 | Overlapping-window (Hann, 50% overlap) variant to remove seams | 3 | 2 | TODO | |
| S15 | Longer training (20k iters) for A1/A2/A3, seed 0, to check conclusions hold | 3 | 2 | TODO | |
| S16 | Runtime: ms/frame and FPS at 640×360 for every method, on one GPU | 3 | 2 | TODO | |
| S17 | Demo video: side-by-side raw vs de-shadowed with lane / YOLOP overlays | 4 | 3 | TODO | |
| S18 | `results/SLIDES_KIT.md`: headline numbers, final figures, one-line takeaways | 4 | 1 | TODO | |

Status values: `TODO`, `RUNNING`, `DONE`, `FAILED (reason)`, `SKIPPED (reason)`.
When every row is `DONE`/`FAILED`/`SKIPPED`, the agent writes the line `ALL_TASKS_DONE` here.

### NEEDS AADYA (the agent lists things only a human can fix; it never waits on them)
1. **EXISTING_CODE path is still missing.** The 11/29 prompt said "Our existing code is at <PATH>", with the placeholder unfilled. Nothing turned up in /data/aarora24 or /mnt/store/aarora24. This blocks S0 (split counts, param count) and S5 (training needs our dataset builder, split files, rendering seeds and model). I won't re-create the split or rendering seeds. Please copy the code into `/mnt/store/aarora24/mlsp_shadow/existing_code/` or write its path in the Setup block. Datasets and weights are no longer blocking: they've been downloaded (see PROGRESS).
2. **git push fails on the server:** `fatal: could not read Username for 'https://github.com'`. There is no credential for the HTTPS remote. Set up a token or SSH key (or `gh auth login`). Commits are being made locally and will push once this works.
3. ~~`/data` is 100% full~~ **Resolved 11/29:** `runs/`, `data/raw/` and `weights/` are symlinks to `/mnt/store/aarora24/mlsp_shadow/` (37 TB free). Put datasets and weights there, e.g. `/mnt/store/aarora24/mlsp_shadow/data_raw/bdd100k`.
4. ~~CONDA_ENV~~ **Resolved:** project venv at `/mnt/store/aarora24/mlsp_shadow/venv`.
5. **GPUs:** at 19:50 ET no GPU had < 2 GB used (all 10 are taken by other users). CPU fallbacks are in use for evaluation. Training will wait for a free GPU.

---

## Game plan by phase

### Phase 0: foundations (Sun 11/29 night → Mon 11/30 morning)
Get one trustworthy evaluation pipeline before training anything. **Launch the S5 training runs as soon as S0 is done**, since they don't depend on the evaluation code.
- **S0:** check every path under "Setup". Move our existing code (dataset builder, model, Step-2 analysis) into the repo layout; don't rewrite it. Check: 1,208 / 195 / 290 images, 4,832 training crops, about 1.86M params for A3; A1 and A2 within ±10% of A3 (widen A1's channels if needed and log it).
- **S1:** one function per metric. Unit tests on toy inputs: PSNR of identical images = ∞ (or capped), inside/outside masks partition the image, the phantom and missed definitions on a hand-made box example.
- **S2 sanity checks.** Record each in PROGRESS.md; if one fails, fix it before going on, or note it under NEEDS AADYA:
  - B0 inside-shadow PSNR on the test set should be close to the progress report's 19.3 dB (same measurement setup).
  - YOLOP on *original* BDD100K test images: drivable mIoU and vehicle mAP@0.5 in the same range as the YOLOP paper's BDD100K numbers (our subset is small, so expect noise).
  - UFLDv2 (CULane weights) on raw CULane shadow and normal splits: F1 roughly in line with the published per-category numbers.

### Phase 1: baselines + main training (Mon 11/30)
- **B1, B2:** as in the spec below. B2's band size is chosen on **val**, never on test.
- **B3:** official ShadowFormer code + pretrained weights (ISTD+ preferred, otherwise SRD; log which). Give it the same image + mask, at the resolution it expects; resize back to 640×360.
- **S5:** first a small sweep on **val** (lr ∈ {1e-4, 2e-4, 4e-4}, seed 0) **for each of A1, A2 and A3**, so every variant gets the same tuning budget. Pick each variant's best lr by val PSNR inside shadows. Then 3 seeds (0, 1, 2) per variant at 4,800 iters. Spread runs over the free GPUs; several small runs can share one GPU.

### Phase 2: the main results (Tue 12/1)
- **S6:** image quality for B0–B3, A1–A3. Learned models: mean ± std over seeds. Also a paired bootstrap (1,000 resamples over test images) for A3 vs A1, A3 vs A2 and A3 vs B1 inside shadows. Report the 95% CI of the difference.
- **S7:** YOLOP on original, shadowed and every method's output. Main slide metrics: phantom rate and missed-in-shadow. Also: the gap to the original-image score ("how much of the shadow damage did we recover?").
- **S8:** CULane with estimated masks, raw vs every method, shadow **and** normal splits. The normal split is the do-no-harm control.
- **S9:** a 4-row grid (input | B1 | B3 | A3 | clean) on test images picked by a fixed rule (e.g., the 25th / 50th / 75th percentile of A3's inside-shadow PSNR), plus 1–2 honest failure cases (lowest A3 PSNR, or a CULane case where F1 drops).

### Phase 3: depth and robustness (Wed 12/2 → Thu 12/3)
This is the *complexity* part of the grade. In priority order:
1. **S10 window ablation:** A3 with 16 / 32 / 64 / global windows (seed 0, then 3 seeds if time). Plot next to the Step-2 oracle curve: "the analysis predicted short windows; training confirms (or not)."
2. **S11 mask robustness:** the exact-mask assumption is the report's biggest stated weakness. Evaluate A3, B1 and B3 with masks that are eroded or dilated (by 3, 7 and 15 px), randomly noisy, and estimated by the same method used on CULane. Plot PSNR inside shadow vs mask quality.
3. **S12 held-out shadow type:** train A3 (and A1) on two shadow types, test on the third (rotate all 3). This tests "learned to reverse our renderer" vs "learned shadows".
4. **S13 better CULane masks:** a pretrained shadow detector if weights are easy to get; otherwise the brightness mask minus YOLOP vehicle boxes (fixes the "dark cars caught as shadow" limitation). Re-run S8 with it.
5. **S14 overlapping windows,** **S15 longer training,** **S16 runtime:** short, cheap, each gives a one-line slide fact.

### Phase 4: slide kit and demo (Thu 12/3 night → Fri 12/4)
- **S17 demo video** (30–45 s, MP4, H.264, ≤ 50 MB): CULane frames come from consecutive video frames. Pick a shadow-heavy sequence and render raw + UFLDv2 lanes (left) vs A3 output + UFLDv2 lanes (right) at 10–15 fps. Add a second, short clip on synthetic BDD images with YOLOP boxes showing phantom obstacles disappearing. If the effect is small or negative, show it honestly.
- **S18 SLIDES_KIT.md:** for each slide, the figure path, 2–3 headline numbers and a one-line takeaway. Tables in slide-ready form (≤ 6 rows, best value in bold). Also backup tables with everything.

---

## Repo layout

```
configs/          one YAML per experiment (variant, seed, lr, window size)
data/             scripts that build the dataset and split files (NO images in git)
osr/              model, losses, Fourier block, datasets
baselines/        B1 relighting, B2 FDA-style, B3 ShadowFormer wrapper
eval/             image metrics, YOLOP eval, UFLDv2/CULane eval, bootstrap
scripts/          train.sh, eval.sh, make_tables.py, make_figures.py, agent_loop.sh
prompts/          the prompt agent_loop.sh gives Claude Code each session
results/          small CSV/JSON results, figures/, demo/, SLIDES_KIT.md (committed)
runs/             checkpoints + logs (NOT committed)
PROGRESS.md       append-only log of what was done, when, and what happened
```

## Setup (fill in before starting; the agent checks these in S0)

```
BDD100K_ROOT=data/raw/bdd100k/dronefreak_BDD100K   # HF mirror (see PROGRESS 11/29); drivable masks in data/raw/bdd100k/dronefreak_drivable
CULANE_ROOT=data/raw/culane         # official test archives; shadow split is list/test_split/test3_shadow.txt (not test5)
YOLOP_WEIGHTS=weights/YOLOP/weights/End-to-end.pth
UFLDV2_WEIGHTS=weights/culane_res34.pth             # CULane ResNet-34
SHADOWFORMER_WEIGHTS=weights/shadowformer_istdplus.pth   # ISTD+
EXISTING_CODE=<path>                # STILL MISSING: our dataset builder, model, Step-2 analysis
CONDA_ENV=/mnt/store/aarora24/mlsp_shadow/venv     # venv on top of conda env hdt2v_feat (torch 2.4.1+cu121)
```
Storage: all large outputs live on `/mnt/store/aarora24/mlsp_shadow/` (`/data` is full). In the repo, `runs/`, `data/raw/` and `weights/` are symlinks to `runs/`, `data_raw/` and `weights/` there.

---

## Experiment specification (from the progress report; do not change)

### Data
- BDD100K val: 1,764 images labelled clear + daytime → 71 removed → **1,693**.
- Split by image: **1,208 train** (4,832 crops of 192×192, cut after splitting), **195 val**, **290 test**, at 640×360.
- Synthetic shadows in linear RGB: `I_c' = I_c · (1 − M(1 − k_c))`. M is a soft mask in [0,1], k in [0.3, 0.6], blue up to +0.1. Three types: tree canopy, vehicle, pole/overpass, placed near the road. The target is the unmodified image.
- Real shadows: 300 random images each from CULane's official **shadow** and **normal** test splits, drawn with a fixed seed and saved to `data/splits/culane_{shadow,normal}_300.txt`.
- **The split, the CULane lists and the shadow-rendering seeds are fixed. Never re-split.**

### Model (A3, full)
- Small U-Net, about 1.86M params. Encoder 24/48/96, middle 192, decoder 96/48/24. Stride-2 conv down, bilinear up. Outputs an RGB correction added to the input. Input = image + mask.
- Each block: a spatial branch (two 3×3 convs) and a frequency branch. Frequency branch: non-overlapping 32×32 windows (replicate pad, capped at feature size) → `rfft2` per channel → `F' = F · exp(f_A + i g_P)`, with f_A and g_P small 1×1 conv nets that also see the resized mask, bounded to ±3 and ±π/4, zero-initialised last layers → `irfft2`. Concatenate the branches → 1×1 conv → residual.
- Loss: `L1(Ŷ,C) + 0.05·L1(|FŶ|,|FC|) + 0.01·mean(1−cos Δφ) + 0.1·(1−SSIM)`, one FFT per crop.
- AdamW, lr 2e-4 (before the S5 sweep), cosine decay, batch 8, 4,800 iterations.

### Variants and baselines (all receive the same mask)
| Name | Method |
|------|--------|
| B0 | No removal (input as output) |
| B1 | Classical relighting: per-channel gain so the mean inside the shadow matches the road just outside (dilated mask), feathered by the soft mask |
| B2 | FDA-style: replace the shadow region's low-frequency amplitude with the reference road's, keep the phase; band size chosen on val |
| B3 | Pretrained ShadowFormer |
| A3 | Full model |
| A1 | Spatial branch only (similar size, same iterations) |
| A2 | Amplitude edits only, phase frozen (g_P = 0) |

### Metrics
- **Image quality (synthetic test):** PSNR, SSIM, RMSE; overall / inside shadow / outside shadow.
- **YOLOP (synthetic test, true masks, vehicles only):** drivable-area mIoU, vehicle mAP@0.5, missed-in-shadow (unmatched GT vehicles with >50% of the box in shadow), phantom rate (detections per 100 images with IoU < 0.3 to every GT vehicle and >50% of the box in shadow). On **original**, **shadowed** and **every method's output**.
- **CULane (UFLDv2, estimated masks):** standard lane F1 (30-px lanes, IoU 0.5) using the official evaluation (or a Python port checked against it), raw vs every method, **shadow** and **normal** splits.
- Learned models: **mean ± std over 3 seeds**.

### Success criteria
Beats B0 and B1 inside shadows; phantom rate goes down; drivable mIoU and mAP move toward the original-image values; lane F1 improves on shadow images without dropping on normal images. **Negative results are fine and get reported honestly.**

---

## RESULTS (generated by `scripts/make_tables.py` from `results/*.csv`; never typed by hand)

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
_The agent fills this in with the exact commands that reproduce every table._

Environment: `PY=/mnt/store/aarora24/mlsp_shadow/venv/bin/python`

Metric unit tests:
```
$PY -m pytest -q tests
```

README results tables: `$PY scripts/make_tables.py`

UFLDv2 lane F1 on raw CULane (S2 reference; writes results/culane_f1.csv):
```
CUDA_VISIBLE_DEVICES=<free gpu> $PY -m eval.run_culane --list data/raw/culane/list/test_split/test3_shadow.txt --split shadow_full --method raw
CUDA_VISIBLE_DEVICES=<free gpu> $PY -m eval.run_culane --list data/raw/culane/list/test_split/test0_normal.txt --split normal_full --method raw
```

BDD100K check and YOLOP on the original clear+daytime val images (S2 reference; writes results/yolop.csv):
```
$PY data/verify_bdd.py --open_n 300
CUDA_VISIBLE_DEVICES=<free gpu> $PY -m eval.run_yolop --stems data/lists/bdd_val_clearday_1764.txt --images data/raw/bdd100k/dronefreak_BDD100K/data/images_100k/100k/val --method original --split val_clearday_1764
```
