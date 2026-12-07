"""Evaluate shadow removal on the public benchmarks (R16) -> results/bench.csv.

Usage:
  python -m eval.run_bench --ds istd_plus --method ours --run B_istd_plus_A2_50k_lr4e-4_s0 [--seed 0]
  python -m eval.run_bench --ds istd_plus --method input              (identity: the shadow image)
  python -m eval.run_bench --ds istd_plus --method ssr --pred_dir DIR (any method's saved outputs, by stem)

Two protocols, both reported:
  full: native resolution; PSNR / SSIM on all / shadow / non-shadow pixels (eval/image_metrics.py, ours).
  256:  the common benchmark protocol (measure_shadow.m style): prediction, target and mask resized to
        256x256 (bicubic / nearest); PSNR and SSIM on the whole image, LAB mean absolute error ("RMSE" in
        the shadow-removal literature) on all / shadow / non-shadow pixels.
Region masks: the dataset mask (ISTD+) or the difference-derived mask (SRD, WSRD+; osr/bench.py).
Rows are keyed (method, seed, ds, protocol, mask): re-running replaces, never duplicates.
Ours-mix validation: --split val --csv results/mix_val.csv (ISTD+ scenes held out of training, scripts/mix_prep.py);
the row's ds is then '<ds>_val'.
"""
import argparse
import csv
import os
from multiprocessing import Pool

import numpy as np
import torch
from PIL import Image
from skimage.color import rgb2lab

from eval.image_metrics import all_metrics, psnr, ssim
from osr.bench import load_item, records

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CSV = os.path.join(ROOT, "results", "bench.csv")
FIELDS = ["method", "seed", "ds", "protocol", "mask", "n", "psnr_all", "psnr_in", "psnr_out", "ssim_all",
          "ssim_in", "ssim_out", "lab_all", "lab_in", "lab_out", "run"]
KEY = ("method", "seed", "ds", "protocol", "mask")


def resize(a, size, nearest=False):
    img = Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8))
    return np.asarray(img.resize(size, Image.NEAREST if nearest else Image.BICUBIC)).astype(np.float64) / 255.0


def lab_mae(pred, target, region):
    d = np.abs(rgb2lab(pred) - rgb2lab(target)).sum(-1)  # per-pixel sum over L, a, b
    return float(d[region].mean()) if region.sum() else float("nan")


def metrics_256(pred, target, mask):
    p, t = resize(pred, (256, 256)), resize(target, (256, 256))
    m = resize(mask, (256, 256), nearest=True) >= 0.5
    regions = dict(all=np.ones_like(m), **{"in": m, "out": ~m})
    out = dict(psnr_all=psnr(p, t), ssim_all=ssim(p, t))
    for k, r in regions.items():
        out[f"lab_{k}"] = lab_mae(p, t, r)
    return out


def metrics_full(pred, target, mask):
    out = all_metrics(pred, target, mask)
    m = mask >= 0.5
    for k, r in dict(all=np.ones_like(m), **{"in": m, "out": ~m}).items():
        out[f"lab_{k}"] = lab_mae(pred, target, r)
    return out


def score(item):
    y, c, m = item
    return metrics_full(y, c, m), metrics_256(y, c, m)


def upsert(rows, CSV=CSV):
    old = list(csv.DictReader(open(CSV))) if os.path.exists(CSV) else []
    keys = {tuple(str(r[k]) for k in KEY) for r in rows}
    old = [r for r in old if tuple(r[k] for k in KEY) not in keys]
    with open(CSV + ".tmp", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(old + [{k: r.get(k, "") for k in FIELDS} for r in rows])
    os.replace(CSV + ".tmp", CSV)


def load_net(run):
    from osr.model import build_cfg
    ck = torch.load(os.path.join(ROOT, "runs", run, "last.pt"), map_location="cuda", weights_only=False)
    net = build_cfg(ck["cfg"]).cuda().eval()
    net.load_state_dict(ck["model"])
    return net


@torch.no_grad()
def predict(net, shadow, mask):
    x = torch.from_numpy(shadow.transpose(2, 0, 1)).float()[None].cuda()
    m = torch.from_numpy(mask).float()[None, None].cuda()
    return net(x, m).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy().astype(np.float64)


def find_pred(pred_dir, stem):
    for ext in (".png", ".jpg", ".jpeg"):
        for name in (stem, stem + "_free", stem + "_no_shadow"):
            p = os.path.join(pred_dir, name + ext)
            if os.path.exists(p):
                return p
    raise FileNotFoundError(f"no prediction for {stem} in {pred_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--run", default="")
    ap.add_argument("--seed", default="")
    ap.add_argument("--pred_dir", default="")
    ap.add_argument("--save_dir", default="", help="also save predictions as PNG (for figures)")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N images")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--split", default="test")
    ap.add_argument("--csv", default=CSV)
    a = ap.parse_args()

    net = load_net(a.run) if a.method.startswith("ours") else None
    recs = records(a.ds, a.split)[: a.limit or None]
    def items():
        for r in recs:
            stem, s, m, c = load_item(r)
            if net is not None:
                y = predict(net, s, m)
            elif a.method == "input":
                y = s
            else:
                y = np.asarray(Image.open(find_pred(a.pred_dir, stem)).convert("RGB")).astype(np.float64) / 255.0
                if y.shape != c.shape:  # some methods pad/crop; compare at the target size
                    y = resize(y, (c.shape[1], c.shape[0]))
            if a.save_dir:
                os.makedirs(a.save_dir, exist_ok=True)
                Image.fromarray((y * 255 + 0.5).astype(np.uint8)).save(os.path.join(a.save_dir, stem + ".png"))
            yield y, c, m

    with Pool(a.workers) as pool:  # metrics on CPU workers while the GPU predicts
        res = list(pool.imap(score, items(), chunksize=1))
    full, p256 = [r[0] for r in res], [r[1] for r in res]
    mask = recs[0].get("mask_src", "dataset")
    rows = []
    for proto, ms in (("full", full), ("256", p256)):
        row = dict(method=a.method, seed=a.seed, ds=a.ds if a.split == "test" else f"{a.ds}_{a.split}", protocol=proto, mask=mask, n=len(ms), run=a.run)
        for k in ms[0]:
            row[k] = round(float(np.nanmean([x[k] for x in ms])), 4)
        rows.append(row)
        print(row)
    if not a.limit:
        upsert(rows, a.csv)


if __name__ == "__main__":
    main()
