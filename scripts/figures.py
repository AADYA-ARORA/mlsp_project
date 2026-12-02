"""Make every figure for the README and slides from results/*.csv and saved outputs.

Usage: python scripts/figures.py [names...]   (default: all; a figure is skipped if its inputs are missing)
Writes results/figures/*.png. Image picks follow fixed rules (documented per function), never by eye.
"""
import csv
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")
SYN = os.path.join(ROOT, "data", "raw", "osr_synth")
OUT = os.path.join(ROOT, "runs", "outputs")

# One fixed colour per method across every figure (categorical slots; baselines muted).
COL = {"B0": "#8a8984", "B1": "#eb6834", "B2": "#eda100", "B3": "#6250d6",
       "A1": "#1baf7a", "A2": "#e87ba4", "A3": "#2a78d6", "raw": "#8a8984"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
NAMES = {"B0": "B0 no removal", "B1": "B1 relighting", "B2": "B2 FDA swap", "B3": "B3 ShadowFormer",
         "A1": "A1 spatial only", "A2": "A2 amplitude only", "A3": "A3 full (ours)"}

plt.rcParams.update({"font.size": 15, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "figure.dpi": 150, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})


def read(name):
    p = os.path.join(RES, name)
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []


def mname(tag):
    b, _, s = tag.rpartition("_s")
    return b if b and s.isdigit() else tag


def agg(rows, key, field):
    g = {}
    for r in rows:
        if r.get(field) not in ("", None):
            g.setdefault(key(r), []).append(float(r[field]))
    return {k: (np.mean(v), np.std(v, ddof=1) if len(v) > 1 else 0.0, len(v)) for k, v in g.items()}


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name + ".png"), facecolor="white")
    plt.close(fig)
    print("wrote", name)


def img(path):
    return np.asarray(Image.open(path).convert("RGB"))


def contour(ax, mask, color="#ffd400"):
    ax.contour(mask, levels=[0.5], colors=[color], linewidths=1.2)


# ---------------------------------------------------------------- quantitative
def fig_psnr_bars():
    """Inside-shadow PSNR on the synthetic test set, every method, mean ± std over seeds."""
    rows = [r for r in read("image_quality.csv") if r["split"] == "test" and r["mask_mode"] == "exact"
            and r["types"] == "all" and r["method"] in NAMES]
    if not rows:
        return
    a = agg(rows, lambda r: r["method"], "psnr_in")
    ms = [m for m in NAMES if m in a]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    y = np.arange(len(ms))[::-1]
    ax.barh(y, [a[m][0] for m in ms], xerr=[a[m][1] for m in ms], color=[COL[m] for m in ms], height=0.62,
            error_kw=dict(ecolor=INK, capsize=3, lw=1.2))
    for yi, m in zip(y, ms):
        ax.text(a[m][0] + max(a[m][1], 0) + 0.3, yi, f"{a[m][0]:.2f}", va="center", color=INK, fontsize=14)
    ax.set_yticks(y, [NAMES[m] for m in ms])
    ax.set_xlabel("PSNR inside the shadow (dB, higher is better)")
    ax.set_xlim(min(a[m][0] for m in ms) - 3, max(a[m][0] for m in ms) + 3)
    ax.grid(axis="y", visible=False)
    save(fig, "psnr_bars")


def fig_oracle_window():
    """Left: Step-2 oracle (val). Right: trained A3 with different windows (test)."""
    orc = read("oracle_windows.csv")
    iq = [r for r in read("image_quality.csv") if r["split"] == "test" and r["mask_mode"] == "exact" and r["types"] == "all"]
    if not orc:
        return
    lab = [r["window"] for r in orc]
    x = np.arange(len(lab))
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw=dict(wspace=0.3))
    ax = axs[0]
    for key, name, c in (("amp_in", "amplitude-only oracle", COL["A3"]), ("gain_in", "per-window gain oracle", COL["B1"]),
                         ("phase_in", "phase-only oracle", COL["A2"])):
        v = [float(r[key]) for r in orc]
        ax.plot(x, v, "-o", color=c, lw=2, ms=8, label=name)
    ax.axhline(float(orc[0]["shadowed_in"]), color=COL["B0"], ls="--", lw=1.5)
    ax.text(0, float(orc[0]["shadowed_in"]) + 0.6, "shadowed input", color=INK2, fontsize=12)
    ax.set_xticks(x, lab)
    ax.legend(frameon=False, fontsize=13, loc="upper right")
    ax.set_xlabel("window size (px)")
    ax.set_ylabel("PSNR inside shadow (dB)")
    ax.set_title("Step-2 oracle (val)", fontsize=15, loc="left")
    tags = {"16": "A3w16", "32": "A3", "64": "A3w64", "global": "A3wglobal"}
    a = agg([r for r in iq if r["method"] in tags.values()], lambda r: r["method"], "psnr_in")
    ax = axs[1]
    have = [(k, a[t]) for k, t in tags.items() if t in a]
    if have:
        xs = np.arange(len(have))
        ax.errorbar(xs, [h[1][0] for h in have], yerr=[h[1][1] for h in have], fmt="-o", color=COL["A3"], lw=2, ms=8, capsize=4)
        for xi, (k, h) in zip(xs, have):
            ax.text(xi, h[0] + max(h[1], 0.02) + 0.04, f"{h[0]:.2f}", ha="center", fontsize=13, color=INK)
        ax.set_xticks(xs, [h[0] for h in have])
        ax.set_xlim(-0.4, len(have) - 0.6)
        ax.set_xlabel("A3 window size (px, at every level)")
        ax.set_ylabel("test PSNR inside shadow (dB)")
        n = max(h[1][2] for h in have)
        ax.set_title(f"Trained A3 (test, {n} seeds)", fontsize=15, loc="left")
    save(fig, "oracle_window")
    # single-panel versions for slides
    for i, name in ((0, "oracle"), (1, "window_ablation")):
        fig2, ax2 = plt.subplots(figsize=(7, 5.6))
        _replot(axs[i], ax2)
        save(fig2, name)


def _replot(src, dst):
    """Copy lines / errorbars / texts of one axis onto a fresh axis (for single-panel slide figures)."""
    for ln in src.get_lines():
        dst.plot(*ln.get_data(), ls=ln.get_linestyle(), marker=ln.get_marker(), color=ln.get_color(), lw=ln.get_linewidth(),
                 ms=ln.get_markersize(), label=ln.get_label())
    for c in src.collections:
        segs = getattr(c, "get_segments", lambda: [])()
        for sg in segs:
            dst.plot(*np.asarray(sg).T, color=c.get_edgecolor()[0], lw=1.5)
    for t in src.texts:
        dst.text(*t.get_position(), t.get_text(), color=t.get_color(), fontsize=t.get_fontsize(), ha=t.get_ha())
    dst.set_xticks(src.get_xticks(), [t.get_text() for t in src.get_xticklabels()])
    dst.set_xlim(src.get_xlim()); dst.set_ylim(src.get_ylim())
    dst.set_xlabel(src.get_xlabel()); dst.set_ylabel(src.get_ylabel())
    if src.get_legend():
        h = [l for l in dst.get_lines() if not l.get_label().startswith("_")]
        if h:
            dst.legend(handles=h, frameon=False, fontsize=13, loc="upper right")


def fig_culane():
    """ΔF1 vs raw on CULane shadow and normal subsets, per method (mean ± std over seeds)."""
    rows = read("culane_f1.csv")
    if not rows:
        return
    for r in rows:
        r["m"] = mname(r["method"])
    a = agg(rows, lambda r: (r["split"], r["m"]), "f1")
    ms = [m for m in ("B1", "B2", "B3", "A1", "A2", "A3") if ("shadow_300", m) in a]
    if not ms:
        return
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    x = np.arange(len(ms))
    w = 0.38
    for i, (sp, c, lab) in enumerate((("shadow_300", "#2a78d6", "shadow split"), ("normal_300", "#8a8984", "normal split (do-no-harm)"))):
        d = [100 * (a.get((sp, m), (np.nan,))[0] - a[(sp, "raw")][0]) for m in ms]
        e = [100 * a.get((sp, m), (0, 0))[1] for m in ms]
        b = ax.bar(x + (i - 0.5) * w, d, w * 0.92, yerr=e, color=c, label=lab, error_kw=dict(ecolor=INK, capsize=3))
        for xi, di in zip(x + (i - 0.5) * w, d):
            ax.text(xi, di + (0.15 if di >= 0 else -0.15), f"{di:+.2f}", ha="center", va="bottom" if di >= 0 else "top", fontsize=11, color=INK)
    ax.axhline(0, color=INK, lw=1)
    ax.set_xticks(x, ms)
    ax.set_ylabel("Δ lane F1 vs raw (points)")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=13)
    ax.grid(axis="x", visible=False)
    save(fig, "culane_delta")


def fig_mask_robust():
    """PSNR inside the true shadow vs the mask the method is given."""
    rows = [r for r in read("image_quality.csv") if r["split"] == "test" and r["types"] == "all"]
    order = ["erode15", "erode7", "erode3", "exact", "dilate3", "dilate7", "dilate15", "noisy", "estimated"]
    modes = [m for m in order if any(r["mask_mode"] == m for r in rows if r["mask_mode"] != "exact")]
    if not modes:
        return
    modes = [m for m in order if m in modes or m == "exact"]
    a = agg(rows, lambda r: (r["method"], r["mask_mode"]), "psnr_in")
    fig, ax = plt.subplots(figsize=(8, 5.6))
    x = np.arange(len(modes))
    for m in ("B1", "B3", "A1", "A3"):
        v = [a.get((m, mo), (np.nan, 0, 0))[0] for mo in modes]
        if sum(~np.isnan(v)) < 2:
            continue
        e = [a.get((m, mo), (np.nan, 0, 0))[1] for mo in modes]
        ax.errorbar(x, v, yerr=e, fmt="-o", color=COL[m], lw=2, ms=7, capsize=3, label=NAMES[m],
                    ls="--" if m == "A1" else "-")
    ax.axvline(modes.index("exact"), color=GRID, lw=6, zorder=0)
    ax.set_xticks(x, [m.replace("erode", "erode ").replace("dilate", "dilate ") for m in modes], rotation=30, fontsize=12)
    ax.legend(frameon=False, fontsize=14, loc="lower center", ncol=2)
    ax.set_ylabel("PSNR inside true shadow (dB)")
    ax.set_xlabel("mask given to the method (px)")
    save(fig, "mask_robustness")


def fig_heldout():
    rows = [r for r in read("image_quality.csv") if r["split"] == "test" and r["types"] != "all" and r["mask_mode"] == "exact"]
    if not rows:
        return
    types = ["tree", "vehicle", "pole"]
    fig, ax = plt.subplots(figsize=(8, 5.6))
    x = np.arange(3)
    w = 0.2
    series = [("A1", "A1 seen", COL["A1"], None), ("A1no", "A1 held out", COL["A1"], "//"),
              ("A3", "A3 seen", COL["A3"], None), ("A3no", "A3 held out", COL["A3"], "//")]
    for i, (pre, lab, c, hatch) in enumerate(series):
        v = []
        for t in types:
            tag = pre + t if pre.endswith("no") else pre
            r = [q for q in rows if q["method"] == tag and q["types"] == t]
            v.append(float(r[0]["psnr_in"]) if r else np.nan)
        ax.bar(x + (i - 1.5) * w, v, w * 0.9, color=c if hatch is None else "white", edgecolor=c, hatch=hatch, lw=1.5, label=lab)
    ax.set_xticks(x, [f"{t}" for t in types])
    ax.set_ylabel("test PSNR inside shadow (dB)")
    lo = np.nanmin([float(r["psnr_in"]) for r in rows])
    ax.set_ylim(lo - 3, None)
    ax.legend(frameon=False, ncol=2, fontsize=14, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    ax.grid(axis="x", visible=False)
    save(fig, "heldout_types")


# ---------------------------------------------------------------- qualitative
def per_image(tag):
    p = os.path.join(RES, "per_image", f"{tag}_test.csv")
    return {r["stem"]: r for r in csv.DictReader(open(p))} if os.path.exists(p) else {}


def crop_box(mask, h=200, w=356):
    ys, xs = np.nonzero(mask >= 0.5)
    cy, cx = int(ys.mean()), int(xs.mean())
    y0 = int(np.clip(cy - h // 2, 0, mask.shape[0] - h))
    x0 = int(np.clip(cx - w // 2, 0, mask.shape[1] - w))
    return slice(y0, y0 + h), slice(x0, x0 + w)


def fig_qualitative():
    """Rows = test images at the 20/40/60/80th percentile of A3 (seed 0) inside-shadow PSNR.
    Columns = input (mask outline) | B1 | B3 | A3 | clean, cropped around the shadow."""
    a3 = per_image("A3_s0")
    cols = [("input", None), ("B1", "B1_s0"), ("B3", "B3_s0"), ("A3", "A3_s0"), ("clean", None)]
    if not a3 or not all(os.path.isdir(os.path.join(OUT, t, "test")) for _, t in cols if t):
        return
    stems = sorted(a3, key=lambda s: float(a3[s]["psnr_in"]))
    picks = [stems[int(q * (len(stems) - 1))] for q in (0.2, 0.4, 0.6, 0.8)]
    pis = {t: per_image(t) for _, t in cols if t}
    fig, axs = plt.subplots(len(picks), len(cols), figsize=(3.6 * len(cols), 2.25 * len(picks)))
    for i, s in enumerate(picks):
        m = np.asarray(Image.open(os.path.join(SYN, "test", "mask", s + ".png"))) / 255.0
        sl = crop_box(m)
        for j, (name, tag) in enumerate(cols):
            ax = axs[i, j]
            p = (os.path.join(SYN, "test", "shadow" if name == "input" else "clean", s + ".png") if tag is None
                 else os.path.join(OUT, tag, "test", s + ".png"))
            ax.imshow(img(p)[sl])
            if name == "input":
                contour(ax, m[sl])
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
            if tag:
                ax.text(4, 16, f"{float(pis[tag][s]['psnr_in']):.1f} dB", color="white", fontsize=12,
                        bbox=dict(facecolor="black", alpha=0.6, pad=2, lw=0))
            if i == 0:
                ax.set_title({"input": "shadowed input", "clean": "clean target", "A3": "A3 (ours)"}.get(name, NAMES.get(name, name)), fontsize=14)
    plt.subplots_adjust(wspace=0.03, hspace=0.05)
    save(fig, "qualitative")


def fig_failure():
    """Left: the test image with A3's lowest inside-shadow PSNR (input | A3 | clean).
    Also: the CULane shadow image where A3 (seed 0) loses the most lanes vs raw (TP drop)."""
    a3 = per_image("A3_s0")
    if not a3 or not os.path.isdir(os.path.join(OUT, "A3_s0", "test")):
        return
    s = min(a3, key=lambda k: float(a3[k]["psnr_in"]))
    m = np.asarray(Image.open(os.path.join(SYN, "test", "mask", s + ".png"))) / 255.0
    panels = [("shadowed input", os.path.join(SYN, "test", "shadow", s + ".png")),
              (f"A3: {float(a3[s]['psnr_in']):.1f} dB inside", os.path.join(OUT, "A3_s0", "test", s + ".png")),
              ("clean target", os.path.join(SYN, "test", "clean", s + ".png"))]
    fig, axs = plt.subplots(1, 3, figsize=(15, 3.1))
    for ax, (t, p) in zip(axs, panels):
        ax.imshow(img(p)); ax.set_title(t, fontsize=14); ax.axis("off")
    contour(axs[0], m)
    save(fig, "failure_synthetic")
    from eval import lane_metrics as L
    names = [l.split()[0] for l in open(os.path.join(ROOT, "data", "splits", "culane_shadow_300.txt")) if l.strip()]
    pr = os.path.join(ROOT, "runs", "culane_pred")
    cul = os.path.join(ROOT, "data", "raw", "culane")
    if not os.path.isdir(os.path.join(pr, "A3_s0")):
        return
    best, key = None, None
    for n in names:
        gt = L.read_culane_lines(os.path.join(cul, n[:-3] + "lines.txt"))
        f = lambda meth: L.image_counts(L.read_culane_lines(os.path.join(pr, meth, n[:-3] + "lines.txt")), gt)
        d = int(f("raw")[0]) - int(f("A3_s0")[0])
        if key is None or d > key:
            best, key = n, d
    if not key or key <= 0:
        return
    fig, axs = plt.subplots(1, 2, figsize=(15, 3.2))
    for ax, (t, meth, p) in zip(axs, (("raw + UFLDv2", "raw", os.path.join(cul, best)),
                                       ("A3 + UFLDv2", "A3_s0", os.path.join(ROOT, "runs", "culane_out", "A3_s0", best[:-3] + "png")))):
        ax.imshow(img(p))
        for lane in L.read_culane_lines(os.path.join(cul, best[:-3] + "lines.txt")):
            ax.plot(*np.array(lane).T, color="white", lw=4, alpha=0.6)
        for lane in L.read_culane_lines(os.path.join(pr, meth, best[:-3] + "lines.txt")):
            ax.plot(*np.array(lane).T, color="#e34948", lw=2)
        ax.set_title(t + " (red) vs ground truth (white)", fontsize=13)
        ax.axis("off")
    mp = os.path.join(ROOT, "runs", "culane_out", "_masks", "est", best[:-3] + "png")
    if os.path.exists(mp):
        mm = np.asarray(Image.open(mp).resize((1640, 590))) / 255.0
        contour(axs[0], mm)
    save(fig, "failure_culane")


def fig_dataset():
    """One val example per shadow type (first val image of each type): clean | shadowed + mask outline."""
    import json
    recs = [json.loads(l) for l in open(os.path.join(ROOT, "data", "splits", "render_val.jsonl"))]
    fig, axs = plt.subplots(2, 3, figsize=(15, 5.6))
    for j, t in enumerate(("tree", "vehicle", "pole")):
        r = next(q for q in recs if q["type"] == t and q["ok"])
        m = np.asarray(Image.open(os.path.join(SYN, "val", "mask", r["stem"] + ".png"))) / 255.0
        axs[0, j].imshow(img(os.path.join(SYN, "val", "clean", r["stem"] + ".png")))
        axs[1, j].imshow(img(os.path.join(SYN, "val", "shadow", r["stem"] + ".png")))
        contour(axs[1, j], m)
        axs[0, j].set_title(f"{t} shadow (k = {r['k'][0]:.2f}, blue {r['k'][2]:.2f})", fontsize=14)
        for ax in axs[:, j]:
            ax.axis("off")
    axs[0, 0].text(-20, 180, "clean", rotation=90, va="center", ha="right", fontsize=14)
    axs[1, 0].text(-20, 180, "shadowed", rotation=90, va="center", ha="right", fontsize=14)
    plt.subplots_adjust(wspace=0.03, hspace=0.08)
    save(fig, "dataset_examples")


def fig_architecture():
    """Schematic of A3: U-Net levels (top) and one block's frequency branch (bottom). No data."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig, ax = plt.subplots(figsize=(14, 7.0))
    ax.set_xlim(0, 14); ax.set_ylim(0, 7.0); ax.axis("off")

    def box(x, y, w, h, text, fc, tc=INK, fs=13, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec="none"))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, weight="bold" if bold else "normal")

    def arrow(x0, y0, x1, y1, c=INK2):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=14, color=c, lw=1.6))

    # top: U-Net
    ys = [5.8, 5.05, 4.3, 3.55]
    chans = ["24", "48", "96", "192"]
    box(0.1, 5.75, 1.5, 0.75, "image +\nmask", "#e4e3df", fs=12)
    for i, (y, c) in enumerate(zip(ys, chans)):
        box(1.9 + i * 0.9, y, 1.2, 0.6, f"block {c}", "#cfe0f6" if i < 3 else "#a9c8ef", fs=12)
        if i < 3:
            box(7.6 - i * 0.9 + 1.8, y, 1.2, 0.6, f"block {c}", "#cfe0f6", fs=12)
            ax.annotate("", xy=(7.6 - i * 0.9 + 1.8, y + 0.3), xytext=(3.1 + i * 0.9, y + 0.3),
                        arrowprops=dict(arrowstyle="-|>", color="#b9b8b2", lw=1.2, ls="--"))
    box(11.6, 5.75, 2.2, 0.75, "output = input\n+ RGB correction", "#e4e3df", fs=12)
    arrow(1.6, 6.1, 1.9, 6.1); arrow(10.6, 6.1, 11.6, 6.1)
    ax.text(5.9, 3.2, "stride-2 conv down, bilinear up, skip connections (dashed); ~1.85M parameters",
            ha="center", fontsize=12, color=INK2)
    # bottom: one block
    y = 0.55
    box(0.1, y + 0.55, 1.4, 0.8, "features x\n+ mask", "#e4e3df", fs=12)
    box(2.0, y + 1.25, 4.4, 0.7, "spatial: 3×3 conv → GELU → 3×3 conv", "#d8efe5", fs=12)
    steps = [("32×32\nwindows", 1.15), ("rfft2", 0.85), ("F·exp(f_A + i·g_P)", 2.5), ("irfft2", 0.85)]
    x = 2.0
    for t, w in steps:
        box(x, y - 0.05, w, 0.8, t, "#2a78d6" if "exp" in t else "#cfe0f6", tc="white" if "exp" in t else INK, fs=12,
            bold="exp" in t)
        if x > 2.0:
            arrow(x - 0.15, y + 0.35, x, y + 0.35)
        x += w + 0.15
    box(x + 0.3, y + 0.55, 1.6, 0.8, "concat →\n1×1 mix", "#e4e3df", fs=12)
    box(x + 2.25, y + 0.55, 1.5, 0.8, "+ x\n(residual)", "#e4e3df", fs=12)
    arrow(1.5, y + 1.05, 2.0, y + 1.55); arrow(1.5, y + 0.85, 2.0, y + 0.35)
    arrow(6.4, y + 1.6, x + 0.3, y + 1.1); arrow(x - 0.15, y + 0.35, x + 0.3, y + 0.75)
    arrow(x + 1.9, y + 0.95, x + 2.25, y + 0.95)
    ax.text(5.45, 0.05, "f_A, g_P: 1×1-conv nets on [log|F|, window mask mean]; bounded ±3 and ±π/4; zero-initialised (block starts as identity)",
            ha="center", fontsize=11.5, color=INK2)
    ax.plot([0.1, 13.8], [2.95, 2.95], color=GRID, lw=1)
    ax.text(0.1, 2.8, "inside every block", fontsize=12, color=INK2, va="top", style="italic")
    save(fig, "architecture")


def fig_long():
    """Test PSNR inside the shadow at 4,800 vs 20,000 iterations for A1/A2/A3 (mean ± std over seeds)."""
    rows = [r for r in read("image_quality.csv") if r["split"] == "test" and r["mask_mode"] == "exact" and r["types"] == "all"]
    a = agg(rows, lambda r: r["method"], "psnr_in")
    if not any(v + "long" in a for v in ("A1", "A2", "A3")):
        return
    fig, ax = plt.subplots(figsize=(8, 5.4))
    x = np.arange(3)
    w = 0.38
    for i, (suf, lab, alpha) in enumerate((("", "4,800 iterations", 0.45), ("long", "20,000 iterations", 1.0))):
        for j, v in enumerate(("A1", "A2", "A3")):
            t = a.get(v + suf)
            if t is None:
                continue
            ax.bar(x[j] + (i - 0.5) * w, t[0], w * 0.92, yerr=t[1], color=COL[v], alpha=alpha,
                   error_kw=dict(ecolor=INK, capsize=3), label=lab if j == 0 else None)
            ax.text(x[j] + (i - 0.5) * w, t[0] + t[1] + 0.15, f"{t[0]:.2f}\n(n={t[2]})", ha="center", fontsize=12, color=INK)
    lo = min(v[0] for k, v in a.items() if k in ("A1", "A2", "A3"))
    ax.set_ylim(lo - 2, None)
    ax.set_xticks(x, ["A1 spatial only", "A2 amplitude only", "A3 full"])
    ax.set_ylabel("test PSNR inside shadow (dB)")
    ax.legend(frameon=False, fontsize=13, loc="upper left")
    ax.grid(axis="x", visible=False)
    save(fig, "long_training")


ALL = {f.__name__[4:]: f for f in (fig_long, fig_architecture, fig_psnr_bars, fig_oracle_window, fig_culane, fig_mask_robust, fig_heldout,
                                    fig_qualitative, fig_failure, fig_dataset)}

if __name__ == "__main__":
    for n in (sys.argv[1:] or ALL):
        ALL[n]()
