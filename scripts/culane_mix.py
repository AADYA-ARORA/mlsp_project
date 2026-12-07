"""Real-road re-evaluation for Ours-mix: UFLDv2 lane F1 on CULane shadow_300 / normal_300 -> results/culane_mix.csv.

Setups (method column):
  raw                 camera frames, no removal
  robust_silt_s0      old "Ours-real": mask-robust model + full-frame SILT mask (rows above the horizon zeroed)
  robust_road6        old demo setup: mask-robust model + road-only SILT map, road grown 6 px (silt_road)
  ours_road25_s0      final Ours (A2 50k, seed 0) + road-only map v2 (road grown 25 px, components > 0.5%; silt_road25)
  robust_road25       mask-robust model + road-only map v2
  mix_road25_s<k>     Ours-mix seed k + road-only map v2
Outputs go to runs/culane_out/<method>/ (eval/culane_apply.py), lane predictions to runs/culane_pred/<method>/.
DEV=1 evaluates on CULane shadow_dev instead (outputs tagged dev_<setup>), used to choose the demo's real-frame model.
Usage: CUDA_VISIBLE_DEVICES=<gpu> python scripts/culane_mix.py [setup ...]   (default: all whose checkpoint exists)
       python scripts/culane_mix.py coverage   (mean map coverage on both lists -> results/culane_mask_coverage.csv)
"""
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PY = sys.executable
CSV = os.path.join(ROOT, "results", "culane_mix.csv")
LISTS = {"shadow_300": "data/splits/culane_shadow_300.txt", "normal_300": "data/splits/culane_normal_300.txt"}
if os.environ.get("DEV"):  # choosing the demo's real-frame model: CULane shadow dev frames (outside the test lists)
    LISTS = {"shadow_dev": "data/splits/culane_shadow_dev.txt"}
ROBUST = "runs/R2augv12c_A2_50k_lr4e-4_s0/last.pt"
SETUPS = {"raw": (None, None),
          "robust_silt_s0": (ROBUST, "silt"),
          "robust_road6": (ROBUST, "silt_road"),
          "ours_road25_s0": ("runs/R2v12c_A2_50k_lr4e-4_s0/last.pt", "silt_road25"),
          "robust_road25": (ROBUST, "silt_road25"),
          **{f"mix_road25_s{k}": (f"runs/Mix_A2_12k_lr1e-4_s{k}/last.pt", "silt_road25") for k in range(3)}}


def run(cmd):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main():
    names = sys.argv[1:] or [s for s, (ck, _) in SETUPS.items() if ck is None or os.path.exists(os.path.join(ROOT, ck))]
    for s in names:
        ck, mask = SETUPS[s]
        for split, lst in LISTS.items():
            if ck is None:
                run([PY, "-m", "eval.run_culane", "--list", lst, "--split", split, "--method", "raw", "--csv", CSV])
                continue
            tag = s if not os.environ.get("DEV") else "dev_" + s
            run([PY, "-m", "eval.culane_apply", "--list", lst, "--method", "ckpt", "--ckpt", ck, "--mask", mask, "--tag", tag])
            run([PY, "-m", "eval.run_culane", "--list", lst, "--split", split, "--method", tag,
                 "--img_root", f"runs/culane_out/{tag}", "--img_ext", "png", "--csv", CSV])


def coverage_summary():
    """Mean statistics of the road-only maps on both lists -> results/culane_mask_coverage.csv
    (from runs/culane_out/_masks/silt_road25_stats.csv, scripts/road_masks.py --v2)."""
    import csv
    import numpy as np
    st = {r["rel"]: r for r in csv.DictReader(open(os.path.join(ROOT, "runs", "culane_out", "_masks", "silt_road25_stats.csv")))}
    out = []
    for split, lst in LISTS.items():
        rs = [st[l.split()[0].lstrip("/")] for l in open(os.path.join(ROOT, lst)) if l.strip()]
        f = lambda k: [float(r[k]) for r in rs if r[k] not in ("", "nan")]
        out.append(dict(split=split, n=len(rs), n_with_road_shadow=len(f("coverage")),
                        coverage_old=round(float(np.mean(f("coverage_old"))), 4), coverage_new=round(float(np.mean(f("coverage"))), 4),
                        map_area_new=round(float(np.mean(f("map_area"))), 5), silt_area=round(float(np.mean(f("silt_area"))), 5)))
    with open(os.path.join(ROOT, "results", "culane_mask_coverage.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(out)


if __name__ == "__main__":
    if sys.argv[1:] == ["coverage"]:
        coverage_summary()
    else:
        main()
