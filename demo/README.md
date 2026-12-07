# Live demo

A Gradio app that runs our models live on one GPU.

| Tab | What it does |
|---|---|
| **Cast a shadow** | Pick a BDD test road (or upload one), paint a shadow or place a preset tree / pole / vehicle shadow, set its darkness. The shadow is rendered with Eq. 1, so the map is known, and the final Ours removes it. YOLOP boxes before and after (phantom cars in red), PSNR inside the shadow against the clean road, time per frame, and the 32×32-window amplitude spectrum where you click. |
| **Real roads** | 10 real dash-cam frames (CULane shadow_300). **Find and remove shadows** shows (1) every shadow the SILT detector finds (amber), (2) the road-only shadow map given to our model (blue), with how much of the detector's road shadow it covers, (3) the output, a fixed-scale "what changed" heatmap (brightness added, 0 to +40 levels) and a before/after wipe slider. |
| **Drive** | A real CULane shadow clip through the same pipeline, then UFLDv2 lanes and YOLOP boxes, raw above and processed below, live FPS, removal on/off. |
| **Your photo** | Upload a road photo: road-only shadow map, output and heatmap. |

**Road-only shadow map** (`scripts/road_masks.py`, `road_keep` + `road_map_v2`): SILT × YOLOP drivable area grown by 25 px (so shadow edges and the shoulders are kept), minus vehicle boxes and the car's hood, then only shadow components larger than 0.5% of the image.

**Model on real frames**: the mask-robust version of Ours (`runs/R2augv12c_A2_50k_lr4e-4_s0`). Ours-mix (Ours fine-tuned on our synthetic shadows plus real benchmark pairs) was not kept: it lost more than 1 dB on our synthetic validation set (README, "Real roads" table). Between the final Ours and the mask-robust model, both with the new map, lane F1 on the CULane shadow dev frames (outside the test lists) chose the mask-robust one.

**Real frames** are picked by a fixed rule (`scripts/demo_pick_frames.py --tag robust_road25`, list in `results/demo/real_frames.csv`): CULane shadow_300 frames outside the Drive clip whose largest road-shadow component covers ≥ 1% of the image and fills ≥ 85% of its outline (solid shadows), with no drop in per-frame lane F1, top 10 by mean brightness gain inside the map, one per video. They are best cases; the median frame gains much less (see the CSV and `runs/demo_pick/frame_scores.csv`).

## Run

On the GPU server, from the repo root (pick a free GPU with `nvidia-smi`):

```
CUDA_VISIBLE_DEVICES=<gpu> /mnt/store/aarora24/mlsp_shadow/venv_demo/bin/python demo/app.py --port 7860
```

Then, on your laptop:

```
ssh -L 7860:localhost:7860 <server>
```

and open <http://localhost:7860/?__theme=light>.

The environment `venv_demo` is the project environment plus `gradio==5.9.1`, `pydantic==2.10.6` and `playwright==1.49.1`.

## Demo video

`results/demo/osr_live_demo.mp4` (1920×1080, about 49 s) was recorded by driving the running app with Playwright:

```
PLAYWRIGHT_BROWSERS_PATH=/mnt/store/aarora24/mlsp_shadow/ms-playwright \
  /mnt/store/aarora24/mlsp_shadow/venv_demo/bin/python scripts/record_live_demo.py
```

It shows Cast a shadow (paint a shadow → YOLOP sees a phantom car → Remove → the phantom is gone), then the first two Real roads frames step by step with the wipe slider. The painted patch was chosen as one where the phantom appears and is removed; most phantoms in that search were not removed. A take is kept only if the app reports exactly one phantom after Cast and none after Remove. Times are measured live on a shared server.
