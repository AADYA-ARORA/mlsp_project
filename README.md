<div align="center">

# Fourier-Domain Shadow Removal for Driving Scenes

**Removing road shadows before a self-driving car's detectors see them.**

Aadya Arora · Susim Roy · Suchir Kohli · Guoshan Wang

Johns Hopkins University · EN.520.612 Machine Learning for Signal Processing · Fall 2026

[**Slides**](results/slides/OSR_story.pdf) · [**Live demo**](#live-demo) · [**Results**](#results) · [**Technical details**](docs/DETAILS.md) · [**Reproduce**](docs/DETAILS.md#how-to-run)

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Gradio demo](https://img.shields.io/badge/demo-Gradio-F97316)
![Parameters](https://img.shields.io/badge/parameters-1.81M-2B7BD6)
![Speed](https://img.shields.io/badge/speed-61%20FPS%20%40%20640×360-1FA67A)

<img src="assets/shadow_maps.gif" width="88%" alt="Road images with shadows, and the shadow map our model is given">

<sub>Each road appears with its shadow, then with the shadow map the model receives (blue). The last clip is a real dash-cam frame from CULane.</sub>

</div>

---

## Overview

Camera-based driving systems can mistake shadows for obstacles or lose lane markings inside them. NHTSA's 2022 phantom-braking investigation of about 695,000 Tesla Model 3/Y cars notes that many complaints described sunny conditions with shadows on the roadway. On CULane, the same lane detector drops from **92.6 F1** on normal frames to **75.1 F1** on shadowed ones.

Physically, a shadow is a smooth, multiplicative dimming of the road. **Inside a small window, that is mostly a change of Fourier amplitude, while the phase (edges, lane markings) stays put.** We turn this into a small network that edits windowed Fourier amplitudes and test it end to end: image quality, vehicle and road detection (YOLOP) and lane detection (UFLDv2).

## Highlights

- 🔬 **A physics-motivated design.** An oracle analysis shows that fixing only the amplitude of 8×8 windows recovers 40.7 dB inside the shadow, while fixing only the phase gives 19.8 dB (input: 19.6 dB).
- 🧱 **A small model.** A 1.81M-parameter U-Net built from *Fourier–Spatial Blocks* runs at 61 FPS on 640×360 frames (16.3 ms).
- 📈 **Strong results on synthetic shadows.** It reaches **42.4 dB** inside the shadow, **+12.5 dB** over classical relighting and **+13.2 dB** over a pretrained ShadowFormer (11.4M parameters).
- ✅ **The Fourier branch matters.** It adds **+1.1 dB** (95% CI [0.79, 1.47]) over a same-size spatial-only network; adding phase edits gives nothing more, as the analysis predicted.
- 🚗 **Driving models recover.** Under our shadows, YOLOP's drivable-road mIoU returns to its clean-image value (89.8 → 91.2), phantom obstacles drop (5.6 → 4.8 per 100 images), and lane F1 returns to its shadow-free value (91.8 → 92.6).
- 🖥️ **A live demo.** Paint a shadow onto a road, watch the detector see a phantom car, remove the shadow, and the phantom disappears.

## Method

<p align="center">
<img src="results/figures/final/arch_overview.png" width="96%" alt="Network overview">
</p>

**(a) Network.** The input is the shadowed image plus its shadow map. The output is the input plus a predicted correction (global residual). Seven Fourier–Spatial Blocks (FSB) sit at four scales (25 / 50 / 100 / 200 channels), and every block also sees the resized shadow map.

<p align="center">
<img src="results/figures/final/arch_block.png" width="96%" alt="Fourier-Spatial Block">
</p>

**(b) Fourier–Spatial Block.** A spatial branch (3×3 conv, GELU, 3×3 conv) runs next to a frequency branch. The frequency branch splits features into 32×32 windows, applies `rfft2`, and a tiny network reads `log(1+|F|)` and the window's shadow-map value and predicts a bounded log-amplitude scale `a`. Then `F' = F · exp(a)`, which scales the amplitude and keeps the phase, followed by the inverse FFT. The last layer is zero-initialised, so each block starts as the identity. The figures are editable in [`results/figures/osr_architecture.drawio`](results/figures/osr_architecture.drawio).

**Loss:** `L1 + 0.05 · amplitude L1 + 0.01 · phase (1 − cos Δφ) + 0.1 · (1 − SSIM)`.
**Training:** AdamW, lr 4e-4, 50k iterations, gradient clipping 1.0, 1k warm-up, 3 seeds; model chosen on validation only.

<details>
<summary><b>Why Fourier, and why local windows?</b> (oracle analysis)</summary>
<br>
<p align="center"><img src="results/figures/final/oracle2.png" width="42%" alt="Oracle analysis"></p>

Given the clean image, an oracle corrects only the amplitude or only the phase of each window. Amplitude-only correction recovers almost everything in small windows, and the benefit fades as windows grow toward the whole image. Shadows are a *local amplitude* effect. This is also why we use local windows instead of the global spectral convolutions of LaMa (Suvorov et al., 2021), which suit inpainting.
</details>

## Results

**Data.** We use 1,680 clear-day BDD100K images (1,198 / 194 / 288 train / val / test), with physically rendered shadows (tree, pole/overpass, vehicle) so every image has an exact shadow-free ground truth. Every method gets the same shadow map.

| Method | Parameters | ms / frame | PSNR in shadow ↑ | SSIM in shadow ↑ | Dark shadows ↑ |
|---|---:|---:|---:|---:|---:|
| Input (no removal) | – | – | 19.70 | 0.861 | 15.98 |
| B1 classical relighting | – | 184.9 (CPU) | 29.97 | 0.963 | 26.77 |
| B2 Fourier swap (FDA-style) | – | 39.5 (CPU) | 18.88 | 0.710 | 18.43 |
| B3 ShadowFormer (pretrained) | 11.4M | 85.2 | 29.24 | 0.957 | 27.81 |
| A1 spatial-only U-Net | 1.79M | 9.1 | 41.31 ± 0.05 | 0.997 | 37.70 ± 0.07 |
| A3 amplitude + phase | 1.85M | 16.4 | 42.23 ± 0.39 | 0.997 | 39.00 ± 0.64 |
| **Ours** (A2, amplitude only) | **1.81M** | 16.3 | **42.44 ± 0.17** | **0.997** | **39.09 ± 0.16** |

<sub>Synthetic test set, 288 images, mean ± std over 3 seeds. Dark shadows: the same images with k ∈ [0.15, 0.4]. Runtime on an RTX A5000, batch 1, 640×360. All tables: <a href="docs/DETAILS.md#results">docs/DETAILS.md</a>.</sub>

<p align="center">
<img src="results/figures/final/grid_zoom.png" width="90%" alt="Input, shadow map, ours, ground truth">
<br><sub>Input · shadow map · <b>Ours</b> · ground truth, with zoomed crops of the shadow region below each row.</sub>
</p>

<table>
<tr>
<td width="50%"><img src="results/figures/final/forest.png" alt="Paired bootstrap confidence intervals"><br><sub><b>Is the gain real?</b> Paired bootstrap 95% CIs over test images.</sub></td>
<td width="50%"><img src="results/figures/final/journey2.png" alt="What worked"><br><sub><b>What worked.</b> Training to convergence with clipping and warm-up crossed a plateau; amplitude-only edits ended highest.</sub></td>
</tr>
<tr>
<td><img src="results/figures/final/robust_masks.png" alt="Mask robustness"><br><sub><b>Imperfect masks.</b> Mask-robust training keeps 33.3 dB with an automatically estimated mask (22.4 dB without).</sub></td>
<td><img src="results/figures/final/efficiency.png" alt="Quality vs size"><br><sub><b>Quality vs size.</b> Higher quality than ShadowFormer at 6× fewer parameters and 5× the speed.</sub></td>
</tr>
</table>

### Does the car see better?

<p align="center">
<img src="results/figures/final/phantom_before_after.png" width="90%" alt="Phantom obstacle before and after removal">
<br><sub>YOLOP on a shadowed road: a phantom car inside the shadow (red, left) disappears after our removal (right).</sub>
</p>

| Driving task (under our shadows) | Shadowed | **Ours** | No shadow |
|---|---:|---:|---:|
| Drivable-road mIoU, YOLOP, dark shadows | 89.76 | **91.18** | 91.19 |
| Phantom obstacles per 100 images, dark shadows | 5.56 | **4.75** | 5.21 |
| Lane F1, UFLDv2, our shadows on CULane roads | 91.82 | **92.60** | 92.61 |

### Real roads

<p align="center">
<img src="assets/real_shadow_maps.png" width="96%" alt="Real dash-cam frames: camera, shadow detector, road-only shadow map">
<br><sub>Real CULane frames: the camera image, every shadow found by the SILT detector (amber), and the road-only shadow map our model receives (blue).</sub>
</p>

On real dash-cam footage there is no shadow-free ground truth, so we measure the lane detector. With the road-only shadow map, the final model gives **72.94 → 73.18 F1** on CULane shadow frames (1 seed) and leaves normal frames essentially unchanged (92.61 → 92.51). The shadow map is the limit on real roads: with an exact map, lanes recover fully (table above).

## Live demo

<p align="center">
<img src="results/demo/poster_live.png" width="90%" alt="Live demo app">
</p>

A Gradio app runs the models live on one GPU:

| Tab | What it does |
|---|---|
| **Cast a shadow** | Paint a shadow (or drop a tree / pole / vehicle shadow) onto a real road, set its darkness, watch YOLOP see a phantom, click **Remove**. It shows the time per frame and the 32×32 amplitude spectrum where you click. |
| **Real roads** | Real dash-cam frames: detected shadows → road-only map → removal, with a "what changed" heatmap and a before/after wipe. |
| **Drive** | A real clip through the full pipeline with lanes and boxes, live FPS, removal on/off. |
| **Your photo** | Upload any road photo. |

```bash
CUDA_VISIBLE_DEVICES=0 python demo/app.py --port 7860
# from your laptop:  ssh -L 7860:localhost:7860 <server>   then open http://localhost:7860
```

A recorded walkthrough is in [`results/demo/osr_live_demo.mp4`](results/demo/osr_live_demo.mp4). Details are in [`demo/README.md`](demo/README.md).

## Getting started

```bash
git clone https://github.com/AADYA-ARORA/mlsp_project.git && cd mlsp_project
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision numpy scipy pillow opencv-python pyyaml scikit-image matplotlib gradio
python -m pytest -q tests          # unit tests for metrics and baselines
```

**Data and weights** (not stored in git): BDD100K (val images + detection and drivable-area labels), CULane (test split and lists), and the YOLOP, UFLDv2, ShadowFormer and SILT weights. Paths and download steps are in [docs/DETAILS.md → Setup](docs/DETAILS.md#setup).

```bash
python data/build_dataset.py --workers 16                              # filter, split (fixed) and render shadows
bash scripts/train.sh configs/R2v12c_A2_50k_lr4e-4_s0.yaml             # train Ours (resumable)
bash scripts/eval_method.sh A3 0 ckpt runs/<run>/last.pt                # image quality + YOLOP + CULane
python scripts/make_tables.py                                           # rebuild the tables in docs/DETAILS.md
```

Every experiment, ablation and table has its exact command in [docs/DETAILS.md → How to run](docs/DETAILS.md#how-to-run).

## Repository structure

```
osr/            model (Fourier–Spatial Blocks), losses, datasets, mask augmentation, oracle analysis
baselines/      B1 relighting, B2 FDA-style swap, B3 ShadowFormer wrapper
data/           dataset filtering, fixed splits, shadow renderers (v1, v2, hard test)
eval/           image metrics, YOLOP and UFLDv2/CULane evaluation, SILT shadow masks, bootstrap
scripts/        training / evaluation launchers, tables, figures, slides
configs/        one YAML per training run
demo/           live Gradio app
results/        CSV results, figures, demo videos, slides
docs/           full method, all results tables, reproduction commands
assets/         README media
```

## Limitations

- The model needs a shadow map. On real roads we use a detector restricted to the road surface, and its quality is the main bottleneck.
- Training shadows are rendered, because real roads have no shadow-free ground truth; we check transfer on real frames and on real photographed shadow pairs (see [docs/DETAILS.md](docs/DETAILS.md)).
- Lane-detection gains on real CULane frames are small so far.

## Acknowledgements

We build on [BDD100K](https://bdd-data.berkeley.edu/), [CULane](https://xingangpan.github.io/projects/CULane.html), [YOLOP](https://github.com/hustvl/YOLOP), [Ultra-Fast-Lane-Detection-v2](https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2), [ShadowFormer](https://github.com/GuoLanqing/ShadowFormer) and the SILT shadow detector, and thank their authors. LaMa (Suvorov et al., *Resolution-robust Large Mask Inpainting with Fourier Convolutions*, 2021) informed our discussion of global vs local Fourier operators. Third-party code and weights keep their own licences.

## Citation

```bibtex
@misc{osr2026shadow,
  title  = {Fourier-Domain Shadow Removal for Driving Scenes},
  author = {Arora, Aadya and Roy, Susim and Kohli, Suchir and Wang, Guoshan},
  year   = {2026},
  note   = {Course project, EN.520.612 Machine Learning for Signal Processing, Johns Hopkins University},
  url    = {https://github.com/AADYA-ARORA/mlsp_project}
}
```
