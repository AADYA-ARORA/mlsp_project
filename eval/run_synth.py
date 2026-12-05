"""Run a method on the synthetic val/test images and compute image-quality metrics.

Usage:
  python -m eval.run_synth --method B1 --split test
  python -m eval.run_synth --method B2 --split val --beta 0.05 --tag B2_b0.05
  python -m eval.run_synth --method ckpt --ckpt runs/A3_lr2e-4_s0/last.pt --tag A3 --seed 0 --split test
  [--mask_mode exact|erode3|dilate7|noisy|estimated ...] [--types tree,vehicle] [--save_outputs]

- Methods: B0 identity, B1 relighting, B2 FDA (--beta), B3 ShadowFormer, B4 StableShadowRemoval (--ckpt dir;
  venv_ssr env), ckpt (an OSR checkpoint).
- The method sees the (possibly perturbed, see eval/mask_perturb.py) mask; metrics always use the
  true rendered mask to define inside/outside.
- Per-image metrics -> results/per_image/<tag>_s<seed>_<split>[_<mask_mode>].csv
  Summary row -> results/image_quality.csv keyed by (method, seed, split, mask_mode, types); upsert.
- --save_outputs keeps PNG outputs in runs/outputs/<tag>_s<seed>/<split>/ (for YOLOP and figures).
"""
import argparse
import csv
import os

import numpy as np
import torch
from PIL import Image

from eval.image_metrics import all_metrics
from osr.data import full_split

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FIELDS = ["method", "seed", "split", "mask_mode", "types", "n_images", "psnr_all", "psnr_in", "psnr_out",
          "ssim_all", "ssim_in", "ssim_out", "rmse_all", "rmse_in", "rmse_out", "ms_per_img"]
KEYS = ("method", "seed", "split", "mask_mode", "types")


def _upsert(path, row, fields=FIELDS, keys=KEYS):
    rows = []
    if os.path.exists(path):
        rows = [r for r in csv.DictReader(open(path)) if tuple(r[k] for k in keys) != tuple(str(row[k]) for k in keys)]
    rows.append({k: row.get(k, "") for k in fields})
    with open(path + ".tmp", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(path + ".tmp", path)


def load_method(a, device):
    """-> callable(img (H,W,3) float, mask (H,W) float) -> (H,W,3) float."""
    if a.method in ("B0", "B1", "B2"):
        from baselines.classical import METHODS
        f = METHODS[a.method]
        return (lambda x, m: f(x, m, beta=a.beta)) if a.method == "B2" else f
    if a.method == "B3":
        from baselines.shadowformer import ShadowFormerB3
        return ShadowFormerB3(device=device)
    if a.method == "B4":  # StableShadowRemoval; run with the venv_ssr environment, --ckpt <checkpoint dir>
        from baselines.ssr import SSRB4
        return SSRB4(a.ckpt, device=device)
    if a.method == "ckpt":
        from osr.model import build_cfg
        ck = torch.load(a.ckpt, map_location=device, weights_only=False)
        net = build_cfg(ck["cfg"]).to(device).eval()
        net.load_state_dict(ck["model"])

        @torch.no_grad()
        def run(x, m):
            t = torch.from_numpy(x.transpose(2, 0, 1)).float()[None].to(device)
            mm = torch.from_numpy(np.asarray(m)).float()[None, None].to(device)
            return net(t, mm).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy().astype(np.float64)
        run.self_mask = getattr(net, "self_mask", False)
        return run
    raise SystemExit(f"unknown method {a.method}")


def upsert(*a, **k):
    from eval.io_retry import retry
    return retry(lambda: _upsert(*a, **k))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--split", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--beta", type=float, default=0.05)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--mask_mode", default="exact")
    ap.add_argument("--types", default="all")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--save_outputs", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    tag = a.tag or a.method
    items = full_split(a.split, None if a.types == "all" else a.types.split(","))
    if a.limit:
        items = items[: a.limit]
    split = a.split if not a.limit else f"{a.split}_smoke{a.limit}"
    from eval.mask_perturb import perturb
    f = load_method(a, a.device)
    out_dir = os.path.join(ROOT, "runs", "outputs", f"{tag}_s{a.seed}", split)
    if a.save_outputs:
        os.makedirs(out_dir, exist_ok=True)
    rows = []
    import time
    t_total = 0.0
    for i, (stem, sh, m, clean) in enumerate(items):
        mi = perturb(m, sh, a.mask_mode, seed=i)
        if a.device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.time()
        y = f(sh, mi)
        if a.device.startswith("cuda"):
            torch.cuda.synchronize()
        t_total += time.time() - t0
        r = dict(stem=stem, **all_metrics(y, clean, m))
        rows.append(r)
        if a.save_outputs:
            p = os.path.join(out_dir, stem + ".png")
            Image.fromarray(np.round(np.clip(y, 0, 1) * 255).astype(np.uint8)).save(p + ".tmp.png")
            os.replace(p + ".tmp.png", p)
    pdir = os.path.join(ROOT, "results", "per_image")
    os.makedirs(pdir, exist_ok=True)
    suffix = "" if a.mask_mode == "exact" else f"_{a.mask_mode}"
    suffix += "" if a.types == "all" else "_" + a.types.replace(",", "+")
    def write_pi():
        with open(os.path.join(pdir, f"{tag}_s{a.seed}_{split}{suffix}.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    from eval.io_retry import retry
    retry(write_pi)
    summ = {k: round(float(np.nanmean([r[k] for r in rows])), 5) for k in rows[0] if k != "stem"}
    row = dict(method=tag, seed=a.seed, split=split, mask_mode=a.mask_mode, types=a.types, n_images=len(rows),
               ms_per_img=round(1000 * t_total / len(rows), 2), **summ)
    upsert(os.path.join(ROOT, "results", "image_quality.csv"), row)
    print(row)


if __name__ == "__main__":
    main()
