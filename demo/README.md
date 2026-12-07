# Live demo

A Gradio app that runs our final models live on one GPU.

| Tab | What it does |
|---|---|
| **Real roads** | Pick one of 6 real dash-cam frames with shadows (CULane shadow category) or upload a road photo, then **Find and remove shadows**. The steps appear one by one: (1) every shadow the SILT detector finds (amber), (2) the road-only shadow map we give our model: the detector's map kept only on YOLOP's drivable area, minus vehicles and the car's hood (blue), (3) our model's output. A before/after slider wipes between the camera frame and our output. The cards show how much of the frame each map covers and the time per step. |
| **Drive** | A real CULane shadow clip through the same pipeline, then UFLDv2 lanes and YOLOP boxes, raw above and processed below, with a live FPS counter and a removal on/off switch. |

Model: the mask-robust version of ours, `runs/R2augv12c_A2_50k_lr4e-4_s0/last.pt` (trained with imperfect shadow maps, since real roads have no exact map).

The 6 gallery frames are best cases, chosen so the removal is clearly visible. `scripts/demo_score_frames.py` scores every CULane shadow-test frame by the fraction of the brightness gap between the shadowed road and the sunlit road that our output closes. The median over scored frames is 0.27; these six score 0.42–0.99 and were picked by eye among the top ones (one per video). On a typical real frame the shadow is only partly lifted, because the shadow map is estimated.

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

The video shows the first two gallery frames step by step, the before/after slider, and the Drive tab with removal switched off and on. Times in the video are measured live on a shared server.
