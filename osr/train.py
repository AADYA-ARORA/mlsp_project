"""Train one OSR variant. Resumable (runs/<name>/last.pt), idempotent (skips runs with DONE).

Usage: python -m osr.train configs/<name>.yaml
Config keys: name, variant (A1/A2/A3), win (32; 0 = global), overlap (False), lr, seed, iters (4800), batch (8),
weight_decay (1e-4), train_types (null = all 3), val_types (null = all 3),
val_every (0 = off; else val PSNR_in every N iters, saved as 'curve' in the result JSON).
Round 2: data (v1 | v2 | v1+v2 training renders), mask_aug (degraded / estimated input masks, osr/maskaug.py;
p_est, p_deg), joint (JointNet: predicts its own mask; mask loss weight mask_w, BCE + soft Dice vs the
rendered mask; for the first 30% of training some samples still get the true mask, decaying from 50%
to 0), widths / blocks (larger models), clip (grad-norm clipping, 0 = off), warmup (linear lr warm-up
iterations before the cosine decay, 0 = off), out_mode (add | gain: multiplicative gain in linear RGB).
Ours-mix: init (a run whose last.pt weights start the training; optimizer and schedule start fresh),
mix (benchmark training sets as 'dataset:split', pooled; osr/bench.py MixBank), mix_frac (share of each batch
taken from them; the rest are our synthetic crops from `data`).
At the end: final val metrics -> results/<name>.json and a row in results/train_runs.csv.
"""
import csv
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import yaml

from eval.image_metrics import all_metrics
from osr.bench import BenchBank, MixBank
from osr.data import CropBank, full_split
from osr.losses import osr_loss
from osr.maskaug import augment
from osr.model import build_cfg, n_params

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULTS = dict(win=32, overlap=False, iters=4800, batch=8, weight_decay=1e-4, train_types=None, val_types=None, ckpt_every=500,
                val_every=0, data="v1", mask_aug=False, p_est=0.2, p_deg=0.6, joint=False, mask_w=0.1,
                widths=None, blocks=None, clip=0.0, warmup=0, out_mode="add", bench=None, bench_scale=1,
                init=None, mix=None, mix_frac=0.5)
RUN_FIELDS = ["name", "variant", "win", "lr", "seed", "iters", "train_types", "params", "val_n",
              "val_psnr_in", "val_psnr_all", "val_ssim_in", "val_rmse_in", "minutes"]


@torch.no_grad()
def predict(net, shadow, mask, device):
    x = torch.from_numpy(shadow.transpose(2, 0, 1)).float()[None].to(device)
    m = torch.from_numpy(mask).float()[None, None].to(device)
    return net(x, m).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy().astype(np.float64)


def evaluate(net, items, device):
    net.eval()
    rows = [all_metrics(predict(net, s, m, device), c, m) for _, s, m, c in items]
    net.train()
    return {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}


def save_atomic(obj, path):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def retry(fn, tries=60, wait=30):
    """/data (results/) is a shared, nearly full disk: retry writes that fail with ENOSPC for up to 30 min."""
    for i in range(tries):
        try:
            return fn()
        except OSError as e:
            if e.errno != 28 or i == tries - 1:
                raise
            print("disk full, retrying in", wait, "s", flush=True)
            time.sleep(wait)


def upsert_csv(path, row, fields, key="name"):
    rows = []
    if os.path.exists(path):
        rows = [r for r in csv.DictReader(open(path)) if r[key] != str(row[key])]
    rows.append({k: row.get(k, "") for k in fields})
    with open(path + ".tmp", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(path + ".tmp", path)


def main():
    cfg = dict(DEFAULTS)
    cfg.update(yaml.safe_load(open(sys.argv[1])))
    for kv in sys.argv[2:]:  # overrides key=value (smoke tests)
        k, v = kv.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    run = os.path.join(ROOT, "runs", cfg["name"])
    os.makedirs(run, exist_ok=True)
    if os.path.exists(os.path.join(run, "DONE")):
        print("DONE exists, skipping", cfg["name"])
        return
    open(os.path.join(run, "RUNNING"), "w").write(time.strftime("%F %T"))
    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    random.seed(cfg["seed"]); np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])

    net = build_cfg(cfg).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    if cfg["warmup"]:
        wu, T = cfg["warmup"], cfg["iters"]
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / wu if s < wu else 0.5 * (1 + math.cos(math.pi * (s - wu) / max(1, T - wu))))
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["iters"])
    gen = torch.Generator().manual_seed(cfg["seed"])
    step, t_spent, curve = 0, 0.0, []
    last = os.path.join(run, "last.pt")
    if os.path.exists(last):
        ck = torch.load(last, map_location=device, weights_only=False)
        net.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        step, t_spent, curve = ck["step"], ck.get("t_spent", 0.0), ck.get("curve", [])
        gen.set_state(ck["gen"].cpu()); torch.set_rng_state(ck["torch_rng"].cpu()); torch.cuda.set_rng_state(ck["cuda_rng"].cpu())
        print(f"resumed at step {step}")
    elif cfg["init"]:
        ck = torch.load(os.path.join(ROOT, "runs", cfg["init"], "last.pt"), map_location=device, weights_only=False)
        net.load_state_dict(ck["model"])
        print("initialised from", cfg["init"], "step", ck["step"])
    print(f"{cfg['name']}: {cfg['variant']} params {n_params(net)} cfg {cfg}", flush=True)

    if cfg["bench"]:  # public benchmark (osr/bench.py); no val set, the recipe is fixed from our own val
        bank = BenchBank(device, cfg["bench"], scale=cfg["bench_scale"])
    else:
        bank = CropBank(device, cfg["train_types"], cfg["data"], est=bool(cfg["mask_aug"]))
        if cfg["mix"]:
            bank = MixBank(bank, BenchBank(device, cfg["mix"]), cfg["mix_frac"])
    print("train crops", bank.n, flush=True)
    t0 = time.time()
    val_items = None
    while step < cfg["iters"]:
        x, m, c, e = bank.batch(gen, cfg["batch"])
        m_in = augment(m, e, gen, cfg["p_est"], cfg["p_deg"]) if cfg["mask_aug"] else m
        if cfg["joint"]:
            logits = net.mask_logits(x)
            pm = torch.sigmoid(logits)
            p_gt = 0.5 * max(0.0, 1 - step / (0.3 * cfg["iters"]))
            use_gt = (torch.rand(x.shape[0], generator=gen) < p_gt).to(device).view(-1, 1, 1, 1).float()
            loss, parts = osr_loss(net.rem(x, use_gt * m_in + (1 - use_gt) * pm), c)
            inter = (pm * m).sum((1, 2, 3))
            dice = 1 - (2 * inter + 1) / (pm.sum((1, 2, 3)) + m.sum((1, 2, 3)) + 1)
            mloss = torch.nn.functional.binary_cross_entropy_with_logits(logits, m) + dice.mean()
            loss = loss + cfg["mask_w"] * mloss
            parts["mask"] = mloss.item()
        else:
            loss, parts = osr_loss(net(x, m_in), c)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if cfg["clip"]:
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["clip"])
        opt.step(); sched.step(); step += 1
        if step % 100 == 0:
            print(f"step {step} loss {loss.item():.4f} " + " ".join(f"{k} {v:.4f}" for k, v in parts.items()), flush=True)
        if cfg["val_every"] and step % cfg["val_every"] == 0 and step < cfg["iters"]:
            if val_items is None:
                val_items = full_split("val", cfg["val_types"])
            v = evaluate(net, val_items, device)
            curve.append(dict(step=step, psnr_in=round(v["psnr_in"], 4)))
            print(f"val step {step} psnr_in {v['psnr_in']:.4f}", flush=True)
        if step % cfg["ckpt_every"] == 0 or step == cfg["iters"]:
            save_atomic(dict(model=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step,
                             gen=gen.get_state(), torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                             t_spent=t_spent + time.time() - t0, cfg=cfg, curve=curve), last)
    minutes = (t_spent + time.time() - t0) / 60

    val = None if cfg["bench"] else evaluate(net, full_split("val", cfg["val_types"]), device)
    if val:
        curve.append(dict(step=step, psnr_in=round(val["psnr_in"], 4)))
    res = dict(cfg, params=n_params(net), val=val, minutes=round(minutes, 2), steps=step, curve=curve)
    with open(os.path.join(run, "result.json"), "w") as f:  # runs/ is on /mnt/store
        json.dump(res, f, indent=1)
    os.makedirs(os.path.join(ROOT, "results", "runs"), exist_ok=True)

    def write_json():
        with open(os.path.join(ROOT, "results", "runs", cfg["name"] + ".json"), "w") as f:
            json.dump(res, f, indent=1)
    retry(write_json)
    if not cfg["bench"]:
      retry(lambda: upsert_csv(os.path.join(ROOT, "results", "train_runs.csv"),
               dict(name=cfg["name"], variant=cfg["variant"], win=cfg["win"], lr=cfg["lr"], seed=cfg["seed"],
                    iters=step, train_types="+".join(cfg["train_types"] or ["all"]), params=n_params(net),
                    val_n=len(full_split("val", cfg["val_types"])), val_psnr_in=round(val["psnr_in"], 4),
                    val_psnr_all=round(val["psnr_all"], 4), val_ssim_in=round(val["ssim_in"], 5),
                    val_rmse_in=round(val["rmse_in"], 4), minutes=round(minutes, 2)), RUN_FIELDS))
    open(os.path.join(run, "DONE"), "w").write(time.strftime("%F %T"))
    os.remove(os.path.join(run, "RUNNING"))
    print("val", val)


if __name__ == "__main__":
    main()
