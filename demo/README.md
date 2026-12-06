# Live demo

A Gradio app that runs our final models live on one GPU.

| Tab | What it does |
|---|---|
| **Cast a shadow** | Pick one of 8 clean BDD100K test roads (or upload one). Paint a shadow with the brush, or place a preset tree / pole / vehicle shadow (click the shadowed image to move it, slider to scale) and choose the darkness *k* ∈ [0.15, 0.6]. The shadow is rendered with our Eq. 1 renderer, so its mask is known. **Remove shadow** runs Ours and shows YOLOP boxes before and after (phantoms in red with a ring, missed cars dashed amber), PSNR inside the shadow against the clean road, the model's time per frame, and the 32×32-window amplitude spectrum (shadowed / Ours / clean) wherever you click. |
| **Drive** | Plays a real CULane shadow sequence: road-only SILT shadow map → mask-robust Ours → UFLDv2 lanes + YOLOP boxes, raw above and processed below, with a live FPS counter and a removal on/off switch. |
| **Your photo** | Upload a road photo → road-only shadow map → Ours. |

Models: Ours = `runs/R2v12c_A2_50k_lr4e-4_s0/last.pt` (synthetic shadows, known mask); mask-robust Ours = `runs/R2augv12c_A2_50k_lr4e-4_s0/last.pt` (real roads, estimated mask). Phantoms and missed cars follow the definitions in `eval/det_metrics.py`; the reference boxes are YOLOP's detections on the clean road.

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

`results/demo/osr_live_demo.mp4` (1920×1080) was recorded by driving the running app with Playwright:

```
PLAYWRIGHT_BROWSERS_PATH=/mnt/store/aarora24/mlsp_shadow/ms-playwright \
  /mnt/store/aarora24/mlsp_shadow/venv_demo/bin/python scripts/record_live_demo.py
```

The painted patch in the video was chosen as one where YOLOP sees a phantom car inside the shadow and none after removal. Most phantoms we tried were *not* removed (see the YOLOP results in the README), so the video shows a case where it works, not a typical one. A take is kept only if the app itself reports one phantom after casting and none after removal.
