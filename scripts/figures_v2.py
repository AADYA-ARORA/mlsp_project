"""Round-2 figures (R9). Every number is read from results/; nothing is typed.

  convergence   val PSNR_in curves: plateau then jump; no clip vs clip + warm-up; 4.8k / 20k / 50k budgets
  showcase      "Selected examples" grid (rule in the docstring of pick_showcase)
  typical       fixed percentile rule (20/40/60/80th percentile of Ours' test PSNR_in)
  failures      lowest Ours PSNR_in test images (backup)
  bars          headline test PSNR_in bars (input, baselines, A1/A2/A3 converged, Ours)
  robustness    test PSNR_in vs mask quality for Ours, Ours mask-robust, B1, B3
  hard          original vs hard test PSNR_in per method
  culane        CULane F1 change vs raw (shadow / normal / controlled)

Usage: python scripts/figures_v2.py [names ...]   (default: all whose inputs exist)
"""
import csv
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
R = os.path.join(ROOT, "results")
FIG = os.path.join(R, "figures")
SYN = os.path.join(ROOT, "data", "raw", "osr_synth")
SEL = json.load(open(os.path.join(R, "final_selection.json"))) if os.path.exists(os.path.join(R, "final_selection.json")) else {}

# reference categorical palette (dataviz skill), fixed order; grays for references / baselines
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
VCOL = {"A1": ORANGE, "A2": BLUE, "A3": AQUA}
VNAME = {"A1": "A1 spatial only", "A2": "A2 amplitude edits", "A3": "A3 amplitude + phase"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight"})


def run_json(name):
    p = os.path.join(R, "runs", name + ".json")
    return json.load(open(p)) if os.path.exists(p) else None


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name + ".png"), facecolor="white")
    plt.close(fig)
    print("wrote", name)


def plateau():
    v = [c["psnr_in"] for p in glob.glob(os.path.join(R, "runs", "*.json")) for j in [json.load(open(p))]
         if j.get("iters") == 50000 for c in j.get("curve", []) if c["step"] == 5000]
    return float(np.median(v))


def convergence():
    pl = plateau()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, (pre, title) in zip(axes, (("R1_{v}_50k_lr4e-4_s0", "No clipping (round-1 recipe)"),
                                       ("R2clip_{v}_50k_lr4e-4_s{s}", "Clip 1.0 + warm-up (round-2 recipe)"))):
        for v in ("A1", "A2", "A3"):
            for s in (0, 1, 2):
                j = run_json(pre.format(v=v, s=s))
                if not j or not j.get("curve"):
                    continue
                c = j["curve"]
                ax.plot([p["step"] / 1000 for p in c], [p["psnr_in"] for p in c], marker="o", ms=4,
                        color=VCOL[v], lw=2, alpha=1.0 if s == 0 else 0.45, label=VNAME[v] if s == 0 else None)
                if "{s}" not in pre:
                    break
        ax.axhline(pl, color=MUTED, lw=1, ls="--")
        ax.text(50, pl - 0.3, f"plateau ≈ {pl:.1f} dB", color=INK2, fontsize=11, va="top", ha="right")
        ax.set_title(title, fontsize=14, color=INK, loc="left")
        ax.set_xlabel("training iterations (thousands)")
    axes[0].set_ylabel("val PSNR inside shadow (dB)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07), fontsize=13)
    axes[1].text(0.02, 0.98, "faint lines = seeds 1, 2", transform=axes[1].transAxes, ha="left", va="top", color=MUTED, fontsize=11)
    save(fig, "convergence")


def read(name):
    p = os.path.join(R, name)
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []


def per_image(tag, split="test", suffix=""):
    p = os.path.join(R, "per_image", f"{tag}_{split}{suffix}.csv")
    return {r["stem"]: r for r in csv.DictReader(open(p))} if os.path.exists(p) else {}


def iq_mean(method, split="test", mode="exact", field="psnr_in"):
    v = [float(r[field]) for r in read("image_quality.csv") if r["method"] == method and r["split"] == split
         and r["mask_mode"] == mode and r["types"] == "all"]
    return (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, len(v)) if v else None


def out_path(tag, stem, split="test"):
    if tag == "input":
        return os.path.join(SYN, split, "shadow", stem + ".png")
    if tag == "clean":
        return os.path.join(SYN, split, "clean", stem + ".png")
    return os.path.join(ROOT, "runs", "outputs", tag, split, stem + ".png")


def mask_of(stem, split="test"):
    return np.asarray(Image.open(os.path.join(SYN, split, "mask", stem + ".png"))) / 255.0


def contour(ax, m, color="#ffd400", lw=1.6):
    ax.contour(m >= 0.5, levels=[0.5], colors=[color], linewidths=lw)


def crop_box(m, h=200, w=356):
    ys, xs = np.nonzero(m >= 0.5)
    cy, cx = int(np.median(ys)), int(np.median(xs))
    y0 = int(np.clip(cy - h // 2, 0, m.shape[0] - h))
    x0 = int(np.clip(cx - w // 2, 0, m.shape[1] - w))
    return slice(y0, y0 + h), slice(x0, x0 + w)


def _off(ax):
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)


def _grid(stems, cols, name, crop=True, label_psnr=True, col_w=3.6, row_h=2.25):
    pis = {t: per_image(t) for _, t in cols if t not in ("input", "clean")}
    b0 = per_image("B0_s0")
    fig, axs = plt.subplots(len(stems), len(cols), figsize=(col_w * len(cols), row_h * len(stems)), squeeze=False)
    for i, s in enumerate(stems):
        m = mask_of(s)
        sl = crop_box(m) if crop else (slice(None), slice(None))
        for j, (title, tag) in enumerate(cols):
            ax = axs[i, j]
            ax.imshow(np.asarray(Image.open(out_path(tag, s)).convert("RGB"))[sl])
            if tag == "input":
                contour(ax, m[sl])
            _off(ax)
            v = b0.get(s) if tag == "input" else pis.get(tag, {}).get(s)
            if label_psnr and v:
                ax.text(0.02, 0.96, f"{float(v['psnr_in']):.1f} dB", transform=ax.transAxes, va="top", color="white",
                        fontsize=13, fontweight="bold", bbox=dict(facecolor="black", alpha=0.6, pad=2, lw=0))
            if i == 0:
                ax.set_title(title, fontsize=15, color=INK)
    plt.subplots_adjust(wspace=0.03, hspace=0.05)
    save(fig, name)


def ours_tag(seed=0):
    return f"{SEL['ours']}_s{seed}"


def typical():
    """Fixed percentile rule: test images at the 20/40/60/80th percentile of Ours (seed 0) PSNR_in."""
    pi = per_image(ours_tag())
    st = sorted(pi, key=lambda k: float(pi[k]["psnr_in"]))
    picks = [st[int(q * (len(st) - 1))] for q in (0.2, 0.4, 0.6, 0.8)]
    _grid(picks, [("input (shadow outlined)", "input"), ("B1 relighting", "B1_s0"), ("B3 ShadowFormer", "B3_s0"),
                  (SEL["ours_label"], ours_tag()), ("ground truth", "clean")], "typical")
    return picks


def pick_showcase(n=4, max_per_type=2, min_area=0.05):
    """Selection rule for "Selected examples": test images whose shadow core covers >= 5% of the frame,
    ranked by Ours (seed 0) PSNR_in gain over the input (B0); at most 2 per shadow type; top 4."""
    pi, b0 = per_image(ours_tag()), per_image("B0_s0")
    recs = {json.loads(l)["stem"]: json.loads(l) for l in open(os.path.join(ROOT, "data", "splits", "render_test.jsonl"))}
    cand = sorted((s for s in pi if recs[s]["ok"] and recs[s]["area"] >= min_area),
                  key=lambda s: -(float(pi[s]["psnr_in"]) - float(b0[s]["psnr_in"])))
    out, per = [], {}
    for s in cand:
        t = recs[s]["type"]
        if per.get(t, 0) < max_per_type:
            out.append(s)
            per[t] = per.get(t, 0) + 1
        if len(out) == n:
            break
    return out


def showcase():
    """2 x 2 examples, each as input | ours | ground truth (wide layout for a 16:9 slide)."""
    picks = pick_showcase()
    cols = [("Input with shadow", "input"), ("After our removal", ours_tag()), ("Ground truth", "clean")]
    pi, b0 = per_image(ours_tag()), per_image("B0_s0")
    fig, axs = plt.subplots(2, 6, figsize=(24, 5.2))
    for e, st in enumerate(picks):
        m = mask_of(st)
        for j, (title, tag) in enumerate(cols):
            ax = axs[e // 2, (e % 2) * 3 + j]
            ax.imshow(np.asarray(Image.open(out_path(tag, st)).convert("RGB")))
            if tag == "input":
                contour(ax, m)
            _off(ax)
            v = b0.get(st) if tag == "input" else pi.get(st) if tag != "clean" else None
            if v:
                ax.text(0.02, 0.96, f"{float(v['psnr_in']):.1f} dB", transform=ax.transAxes, va="top", color="white",
                        fontsize=15, fontweight="bold", bbox=dict(facecolor="black", alpha=0.6, pad=2, lw=0))
            if e < 2:
                ax.set_title(title, fontsize=18, color=INK)
    plt.subplots_adjust(wspace=0.03, hspace=0.06)
    save(fig, "showcase")
    return picks


def failures():
    """Backup: the 3 test images with the lowest Ours (seed 0) PSNR_in."""
    pi = per_image(ours_tag())
    picks = sorted(pi, key=lambda k: float(pi[k]["psnr_in"]))[:3]
    _grid(picks, [("input (shadow outlined)", "input"), (SEL["ours_label"], ours_tag()), ("ground truth", "clean")],
          "failures", crop=False, col_w=4.6, row_h=2.65)
    return picks


def bars():
    rows = [("No removal (input)", "B0", MUTED), ("B2 Fourier swap", "B2", MUTED), ("B3 ShadowFormer", "B3", MUTED),
            ("B1 relighting", "B1", MUTED)]
    for v in ("A1", "A3", "A2"):
        t = SEL["conv"][v]
        rows.append((SEL["ours_label"] if t == SEL["ours"] else VNAME[v] + " (ours, same size)", t,
                     BLUE if t == SEL["ours"] else "#9cbfe9"))
    rows = [r for r in rows if iq_mean(r[1])]
    fig, ax = plt.subplots(figsize=(11, 0.62 * len(rows) + 1.2))
    for i, (lab, m, c) in enumerate(rows):
        mu, sd, n = iq_mean(m)
        ax.barh(i, mu - 15, left=15, color=c, height=0.62, xerr=sd if n > 1 else None, ecolor=INK2, capsize=3)
        ax.text(mu + (sd if n > 1 else 0) + 0.3, i, f"{mu:.1f} dB", va="center", fontsize=14, color=INK,
                fontweight="bold" if m == SEL["ours"] else "normal")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=14)
    ax.set_xlim(15, max(iq_mean(r[1])[0] for r in rows) + 4)
    ax.set_xlabel("PSNR inside the shadow, synthetic test set (dB, higher is better)")
    ax.grid(axis="y", visible=False)
    save(fig, "bars")


def hard():
    ms = [("Input", "B0"), ("B1 relighting", "B1"), ("B3 ShadowFormer", "B3"), (SEL["ours_label"], SEL["ours"])]
    ms = [m for m in ms if iq_mean(m[1]) and iq_mean(m[1], "test_hard")]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    x = np.arange(len(ms))
    for k, (sp, lab, c) in enumerate((("test", "original test (k 0.3-0.6)", "#9cbfe9"), ("test_hard", "hard test (k 0.15-0.4)", BLUE))):
        vals = [iq_mean(m, sp) for _, m in ms]
        ax.bar(x + (k - 0.5) * 0.38, [v[0] for v in vals], 0.36, color=c, label=lab,
               yerr=[v[1] if v[2] > 1 else 0 for v in vals], ecolor=INK2, capsize=3)
        for xi, v in zip(x, vals):
            ax.text(xi + (k - 0.5) * 0.38, v[0] + (v[1] if v[2] > 1 else 0) + 0.6, f"{v[0]:.1f}", ha="center", fontsize=12)
    ax.set_xticks(x, [m[0] for m in ms], fontsize=13)
    ax.set_ylabel("PSNR inside shadow (dB)")
    ax.set_ylim(0, 48)
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)
    save(fig, "hard")


ROB_MODES = ["exact", "erode3", "erode7", "erode15", "dilate3", "dilate7", "dilate15", "noisy", "estimated"]


def robustness():
    ms = [(SEL["ours_label"], SEL["ours"], BLUE), ("B1 relighting", "B1", ORANGE), ("B3 ShadowFormer", "B3", AQUA)]
    if SEL.get("robust"):
        ms.insert(1, (SEL["robust_label"], SEL["robust"], MAGENTA))
    fig, ax = plt.subplots(figsize=(12, 4.6))
    for lab, m, c in ms:
        ys = [iq_mean(m, "test", mm) for mm in ROB_MODES]
        ax.plot(range(len(ROB_MODES)), [y[0] if y else np.nan for y in ys], marker="o", color=c, lw=2, ms=7, label=lab)
    b0 = iq_mean("B0")
    if b0:
        ax.axhline(b0[0], color=MUTED, ls="--", lw=1)
        ax.text(len(ROB_MODES) - 1, b0[0] + 0.3, "no removal", color=INK2, ha="right", fontsize=11)
    ax.set_xticks(range(len(ROB_MODES)), ["exact", "erode 3", "erode 7", "erode 15", "dilate 3", "dilate 7",
                                          "dilate 15", "noisy", "estimated"], fontsize=12)
    ax.set_ylabel("PSNR inside shadow (dB)")
    ax.set_xlabel("mask given to the method (metrics always use the true mask)")
    ax.legend(loc="upper right", ncol=2)
    save(fig, "robustness")


def culane():
    rows = read("culane_f1.csv")
    f1 = {}
    for r in rows:
        b, _, sd = r["method"].rpartition("_s")
        f1.setdefault((r["split"], b if sd.isdigit() else r["method"]), []).append(100 * float(r["f1"]))
    ms = [("B1 relighting\n(brightness mask)", "B1"), ("B3 ShadowFormer\n(brightness mask)", "B3"),
          (SEL["ours_label"] + "\n(brightness mask)", SEL["ours"])]
    if SEL.get("real"):
        ms.append((SEL["real_label"].replace(" + ", "\n(") + ")", SEL["real"]))
    splits = [("shadow_300", "real shadows (CULane shadow split)"), ("normal_300", "no shadows (normal split)")]
    fig, ax = plt.subplots(figsize=(11, 4.4))
    x = np.arange(len(ms))
    for k, (sp, lab) in enumerate(splits):
        raw = np.mean(f1[(sp, "raw")])
        d = [np.mean(f1[(sp, m)]) - raw if (sp, m) in f1 else np.nan for _, m in ms]
        ax.bar(x + (k - 0.5) * 0.38, d, 0.36, color=[ORANGE, BLUE][k], label=lab)
        for xi, v in zip(x, d):
            if not np.isnan(v):
                ax.text(xi + (k - 0.5) * 0.38, v + (0.08 if v >= 0 else -0.08), f"{v:+.2f}", ha="center",
                        va="bottom" if v >= 0 else "top", fontsize=12)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(x, [m[0] for m in ms], fontsize=13)
    ax.set_ylabel("lane F1 change vs raw (points)")
    lo = min(np.nanmin([np.mean(f1[(sp, m)]) - np.mean(f1[(sp, "raw")]) for sp, _ in splits for _, m in ms if (sp, m) in f1]), 0)
    ax.set_ylim(lo - 0.9, 1.3)
    ax.legend(loc="lower right")
    ax.grid(axis="x", visible=False)
    save(fig, "culane")


def main():
    want = sys.argv[1:] or ["convergence", "bars", "hard", "robustness", "culane", "typical", "showcase", "failures"]
    picks = {}
    for n in want:
        r = globals()[n]()
        if r:
            picks[n] = r
    if picks:
        p = os.path.join(R, "figure_picks.json")
        old = json.load(open(p)) if os.path.exists(p) else {}
        old.update(picks)
        json.dump(old, open(p, "w"), indent=1)


if __name__ == "__main__":
    main()
