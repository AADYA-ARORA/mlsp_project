"""Figures for the graduate version of the story deck (results/figures/final/). Every number is read from
results/*.csv / *.json; example picks follow the rules written to results/figures/final/selection.md.

Charts are drawn at the size they occupy on the slide (figsize in inches = slide inches), so font sizes are
the printed point sizes (all >= 14 pt).
Usage: python scripts/story_figures2.py [--only name,name]
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from story_figures import (BOLD, CUL, GRID_SYN, OURS, PHANTOM, REG, ROADS, ROOT, SYN, font, load, mean_psnr_in,  # noqa: E402
                           rows)

sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "results", "figures", "final")
RES = os.path.join(ROOT, "results")
INK, BLUE, AMBER, GREY, LGREY, MUTED = "#171A1E", "#2B7BD6", "#F2B705", "#6B7280", "#D5D9DE", "#A3A9B1"
RED = (222, 45, 45)
DPI = 250
GRID3 = GRID_SYN[:3]                     # vehicle, pole, tree (same picks as selection.md)


def mpl():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager
    import matplotlib.pyplot as plt
    for f in (BOLD, REG):
        font_manager.fontManager.addfont(f)
    plt.rcParams.update({"font.family": "Carlito", "font.size": 16, "axes.edgecolor": MUTED, "axes.linewidth": 1.0,
                         "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK, "savefig.dpi": DPI,
                         "xtick.labelsize": 16, "ytick.labelsize": 16, "axes.labelsize": 16})
    return plt


def spines(ax, keep=("left", "bottom")):
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(s in keep)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), facecolor="white")
    import matplotlib.pyplot as plt
    plt.close(fig)


def iq_all(method, split="test", mode="exact", field="psnr_in"):
    v = [float(r[field]) for r in rows("image_quality.csv")
         if r["method"] == method and r["split"] == split and r["mask_mode"] == mode and r["types"] == "all"]
    return float(np.mean(v)), len(v)


def per_image(tag, split="test", field="psnr_in"):
    return {r["stem"]: float(r[field]) for r in csv.DictReader(open(os.path.join(RES, "per_image", f"{tag}_{split}.csv")))}


# ------------------------------------------------------------------ phantom (slides 4 and 21, video)
def phantom_panels():
    """Input and Ours for the phantom example, YOLOP boxes (conf >= 0.25) drawn; boxes under 20 px hidden except the
    phantom; a 2.5x circular zoom inset with a red ring around the phantom (blue ring on Ours, same place)."""
    from eval import det_metrics as D
    from eval.run_yolop import gt_vehicles, stem_map
    s, sp = PHANTOM
    labs = stem_map(os.path.join(ROOT, "data/raw/bdd100k/dronefreak_BDD100K/data/labels/100k/val"), [".json"])
    mask = np.asarray(Image.open(os.path.join(SYN, sp, "mask", s + ".png"))) / 255.0
    gt = gt_vehicles(labs[s], 0.5, 0.5)
    W, H = 1920, 1080
    sc = W / 640
    info = {}
    ph_box = None
    for tag, meth, src in (("in", "shadowed", os.path.join(SYN, sp, "shadow", s + ".png")),
                           ("ours", f"{OURS}_s0", os.path.join(ROOT, "runs", "outputs", f"{OURS}_s0", sp, s + ".png"))):
        base = load(src, (W, H))
        im = base.copy()
        d = ImageDraw.Draw(im)
        o = np.load(os.path.join(ROOT, "runs", "yolop_pred", meth, "synth_" + sp, s + ".npz"))["det_op"]
        o = o[o[:, 4] >= 0.25]
        n_ph = 0
        for b in o:
            is_ph = D.per_image_shadow_errors(b[None, :4], b[None, 4], gt, mask)["phantoms"] > 0
            bw, bh = b[2] - b[0], b[3] - b[1]
            box = [b[0] * sc, b[1] * sc, b[2] * sc, b[3] * sc]
            if is_ph:
                n_ph += 1
                ph_box = b[:4].copy()
                d.rectangle(box, outline=RED, width=6)
            elif min(bw, bh) >= 20:
                d.rectangle(box, outline=(255, 255, 255), width=4)
        info[tag] = n_ph
        # zoom inset: circle of diameter D around the phantom location, magnified 2.5x relative to this panel
        if ph_box is None:
            raise SystemExit("no phantom on the input")
        cx, cy = (ph_box[0] + ph_box[2]) / 2 * sc, (ph_box[1] + ph_box[3]) / 2 * sc
        Dm = 380
        src_r = Dm / 2 / 2.5
        crop = im.crop((int(cx - src_r), int(cy - src_r), int(cx + src_r), int(cy + src_r))).resize((Dm, Dm), Image.LANCZOS)
        ring = RED if tag == "in" else (43, 123, 214)
        circ = Image.new("L", (Dm, Dm), 0)
        ImageDraw.Draw(circ).ellipse((0, 0, Dm - 1, Dm - 1), fill=255)
        ix, iy = 70, 70                     # inset in the empty sky, top left
        im.paste(crop, (ix, iy), circ)
        d = ImageDraw.Draw(im)
        d.ellipse((ix - 5, iy - 5, ix + Dm + 5, iy + Dm + 5), outline=ring, width=12)
        # small ring around the source spot and a thin leader line to the inset
        d.ellipse((cx - src_r, cy - src_r, cx + src_r, cy + src_r), outline=ring, width=6)
        ang = np.arctan2((iy + Dm / 2) - cy, (ix + Dm / 2) - cx)
        p0 = (cx + src_r * np.cos(ang), cy + src_r * np.sin(ang))
        p1 = (ix + Dm / 2 - (Dm / 2 + 6) * np.cos(ang), iy + Dm / 2 - (Dm / 2 + 6) * np.sin(ang))
        d.line([p0, p1], fill=ring, width=5)
        im.save(os.path.join(OUT, f"phantom_{tag}.png"))
    box_px = [int(round(v)) for v in ph_box]
    return dict(stem=s, phantoms=info, box=box_px, box_area_pct=round(100 * (box_px[2] - box_px[0]) * (box_px[3] - box_px[1]) / (640 * 360), 2))


# ------------------------------------------------------------------ real road photos (slide 5)
ROAD_CROP = (0.08, 0.75)       # keep rows 8%..75% of the 590-px frame (drops the logo on top and hood + clock below)


def roads_clean():
    out = []
    for i, n in enumerate(ROADS):
        im = Image.open(os.path.join(CUL, n)).convert("RGB")
        W, H = im.size
        t, b = int(ROAD_CROP[0] * H), int(ROAD_CROP[1] * H)
        h = b - t
        w = int(round(h * 2.4))
        x0 = (W - w) // 2
        im.crop((x0, t, x0 + w, b)).save(os.path.join(OUT, f"roads_{i + 1}.jpg"), quality=94)
        out.append((n, (x0, t, w, h)))
    return out


# ------------------------------------------------------------------ why Fourier (slide 7)
def why_fourier2():
    """Same window rule as story_figures.why_fourier, re-laid out at slide size with readable plots."""
    plt = mpl()
    best, s, by, bx = -1, None, 0, 0
    for st, _ in GRID_SYN:
        c_ = np.asarray(Image.open(os.path.join(SYN, "test", "clean", st + ".png")).convert("L"), np.float64) / 255
        m_ = np.asarray(Image.open(os.path.join(SYN, "test", "mask", st + ".png")).convert("L"), np.float64) / 255
        for y in range(0, 360 - 32, 8):
            for x in range(0, 640 - 32, 8):
                if m_[y:y + 32, x:x + 32].min() >= 0.95:
                    e = c_[y:y + 32, x:x + 32].std()
                    if e > best:
                        best, s, by, bx = e, st, y, x
    g = lambda p: np.asarray(Image.open(p).convert("L"), np.float64) / 255
    wins = {"Shadowed": g(os.path.join(SYN, "test", "shadow", s + ".png")),
            "Ours": g(os.path.join(ROOT, "runs", "outputs", f"{OURS}_s0", "test", s + ".png")),
            "Clean": g(os.path.join(SYN, "test", "clean", s + ".png"))}
    ims = {k: v[by:by + 32, bx:bx + 32] for k, v in wins.items()}
    pw, ph = 256, 144
    px = int(np.clip(bx + 16 - pw / 2, 0, 640 - pw))
    py = int(np.clip(by + 16 - ph / 2, 0, 360 - ph))
    rgb = np.asarray(Image.open(os.path.join(SYN, "test", "shadow", s + ".png")).convert("RGB"))[py:py + ph, px:px + pw]
    Fc = np.fft.rfft2(ims["Clean"])
    mag = np.abs(Fc).ravel()
    mag[0] = -1
    idx = np.argsort(-mag)[:12]
    spec = {k: np.fft.rfft2(v).ravel()[idx] for k, v in ims.items()}
    fig = plt.figure(figsize=(7.1, 5.0))
    gs = fig.add_gridspec(2, 4, width_ratios=[1.75, 1, 1, 1], height_ratios=[1, 1.35], wspace=0.12, hspace=0.42,
                          left=0.01, right=0.985, top=0.93, bottom=0.11)
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(rgb, interpolation="lanczos")
    ax.add_patch(plt.Rectangle((bx - px - 0.5, by - py - 0.5), 32, 32, fill=False, ec=AMBER, lw=2.5))
    ax.set_title("Road, 32×32 window", loc="left", fontsize=16, fontweight="bold", pad=6)
    ax.axis("off")
    for j, k in enumerate(ims):
        a = fig.add_subplot(gs[0, 1 + j])
        a.imshow(ims[k], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        a.set_title(k, loc="left", fontsize=16, fontweight="bold", color=BLUE if k == "Ours" else INK, pad=6)
        a.axis("off")
    sub = gs[1, :].subgridspec(1, 2, wspace=0.28)
    x = np.arange(1, len(idx) + 1)
    cols = {"Shadowed": GREY, "Ours": BLUE}
    for j, (title, fn, yl) in enumerate((("Amplitude |F|", np.abs, None), ("Phase (rad)", np.angle, (-3.5, 3.5)))):
        a = fig.add_subplot(sub[0, j])
        a.plot(x, fn(spec["Clean"]), color=LGREY, lw=6, solid_capstyle="round", zorder=1, label="Clean")
        a.plot(x, fn(spec["Shadowed"]), "o", color=GREY, ms=6, zorder=2, label="Shadowed")
        a.plot(x, fn(spec["Ours"]), "o", color=BLUE, ms=6, zorder=3, label="Ours")
        a.set_title(title, loc="left", fontsize=16, fontweight="bold", pad=6)
        a.set_xlabel("12 strongest frequencies", fontsize=15)
        a.set_xticks([])
        if yl:
            a.set_ylim(*yl)
            a.set_yticks([-3, 0, 3])
        else:
            a.set_ylim(0, None)
            a.set_yticks([])
        spines(a)
        if j == 0:
            a.legend(frameon=False, fontsize=14, loc="upper right", handlelength=1.2, borderaxespad=0)
    save(fig, "why_fourier2.png")
    dphi = {k: float(np.abs(np.angle(spec[k] / spec["Clean"])).mean()) for k in ("Shadowed", "Ours")}
    ratio = {k: float(np.median(np.abs(spec[k]) / np.abs(spec["Clean"]))) for k in ("Shadowed", "Ours")}
    return dict(stem=s, window=(int(by), int(bx)), mean_abs_phase_diff=dphi, median_amp_ratio=ratio)


def oracle2():
    plt = mpl()
    r = rows("oracle_windows.csv")
    xs = np.arange(len(r))
    amp = [float(x["amp_in"]) for x in r]
    ph = [float(x["phase_in"]) for x in r]
    sh = float(r[0]["shadowed_in"])
    labels = [x["window"] for x in r]
    fig, ax = plt.subplots(figsize=(4.5, 5.0))
    ax.axhline(sh, color=MUTED, lw=1.5, ls=(0, (4, 3)), zorder=1)
    ax.plot(xs, ph, color=GREY, lw=2.5, marker="o", ms=6, zorder=2)
    ax.plot(xs, amp, color=BLUE, lw=3, marker="o", ms=7, zorder=3)
    ax.annotate(f"{amp[0]:.1f}", (0, amp[0]), xytext=(8, 2), textcoords="offset points", fontsize=18, fontweight="bold", color=BLUE)
    ax.annotate(f"{ph[0]:.1f}", (0, ph[0]), xytext=(0, 9), textcoords="offset points", fontsize=18, fontweight="bold", color=GREY,
                ha="center")
    ax.text(len(xs) - 1, amp[-1] + 1.6, "Fix amplitude\nonly", color=BLUE, fontsize=15, fontweight="bold", ha="right", va="bottom")
    ax.text(2.5, (np.interp(2.5, xs, amp) + np.interp(2.5, xs, ph)) / 2 - 1.5, "Fix phase only", color=GREY, fontsize=15,
            fontweight="bold", ha="center", va="center")
    ax.text(len(xs) - 1, sh - 0.6, f"Shadowed input {sh:.1f}", color=GREY, fontsize=14, ha="right", va="top")
    ax.set_xticks(xs, labels)
    ax.set_xlabel("Window size (px)")
    ax.set_ylabel("PSNR inside shadow (dB)")
    ax.set_ylim(14, 44)
    ax.set_yticks([20, 30, 40])
    ax.tick_params(length=0)
    ax.grid(axis="y", color="#EEF0F2", lw=1)
    spines(ax, ("bottom",))
    fig.subplots_adjust(left=0.18, right=0.98, top=0.97, bottom=0.15)
    save(fig, "oracle2.png")
    return dict(amp8=amp[0], ph8=ph[0], shadowed=sh)


# ------------------------------------------------------------------ visual results, 3 rows with zooms (slide 13)
def zoom_box(mask, aspect=3.0, frac=0.42):
    """Window of width frac*W (and height width/aspect) centred on the shadow's centroid, inside the image."""
    H, W = mask.shape
    ys, xs = np.nonzero(mask >= 0.5)
    cy, cx = ys.mean(), xs.mean()
    w = int(frac * W)
    h = int(w / aspect)
    x0 = int(np.clip(cx - w / 2, 0, W - w))
    y0 = int(np.clip(cy - h / 2, 0, H - h))
    return x0, y0, w, h


def grid_zoom():
    cw = 960
    ch = cw * 9 // 16
    zh = cw // 3
    gap, zgap = 22, 10
    cols = 4
    pi_in, pi_ours = per_image("B0_s0"), per_image(f"{OURS}_s0")
    Wt = cols * cw + (cols - 1) * gap
    Ht = len(GRID3) * (ch + zgap + zh) + (len(GRID3) - 1) * 46
    canvas = Image.new("RGB", (Wt, Ht), "white")
    meta = []
    y = 0
    for s, typ in GRID3:
        m = np.asarray(Image.open(os.path.join(SYN, "test", "mask", s + ".png")).convert("L")) / 255.0
        x0, y0, w, h = zoom_box(m)
        srcs = [os.path.join(SYN, "test", "shadow", s + ".png"), None,
                os.path.join(ROOT, "runs", "outputs", f"{OURS}_s0", "test", s + ".png"), os.path.join(SYN, "test", "clean", s + ".png")]
        for j, p in enumerate(srcs):
            if p is None:
                im = Image.fromarray(np.round(m * 255).astype(np.uint8)).convert("RGB").resize((cw, ch), Image.LANCZOS)
            else:
                full = Image.open(p).convert("RGB")
                im = full.resize((cw, ch), Image.LANCZOS)
            d = ImageDraw.Draw(im)
            k = cw / 640
            d.rectangle([x0 * k, y0 * k, (x0 + w) * k, (y0 + h) * k], outline=(255, 255, 255) if j != 1 else (150, 150, 150), width=4)
            canvas.paste(im, (j * (cw + gap), y))
            if p is not None:
                z = full.crop((x0, y0, x0 + w, y0 + h)).resize((cw, zh), Image.LANCZOS)
                canvas.paste(z, (j * (cw + gap), y + ch + zgap))
        meta.append(dict(stem=s, type=typ, zoom=(x0, y0, w, h), psnr_in_input=pi_in[s], psnr_in_ours=pi_ours[s]))
        y += ch + zgap + zh + 46
    canvas.save(os.path.join(OUT, "grid_zoom.png"))
    return meta


# ------------------------------------------------------------------ forest plot (slide 15)
def forest():
    plt = mpl()
    bs = {(r["a"], r["b"], r["metric"], r["split"]): r for r in rows("bootstrap.csv")}
    items = [("B1", "Classical relighting"), ("B3", "ShadowFormer"), ("A1conv", "Spatial-only U-Net (A1)"), ("A3conv", "Amplitude + phase (A3)")]
    fig, ax = plt.subplots(figsize=(11.6, 3.9))
    ys = np.arange(len(items))[::-1]
    out = []
    for y, (b, lab) in zip(ys, items):
        r = bs[(OURS, b, "psnr_in", "test")]
        m, lo, hi = float(r["mean_diff"]), float(r["ci_lo"]), float(r["ci_hi"])
        sig = lo > 0
        col = BLUE if sig else GREY
        ax.plot([lo, hi], [y, y], color=col, lw=5, solid_capstyle="round")
        ax.plot([m], [y], "o", color=col, ms=11, mec="white", mew=2, zorder=3)
        ax.text(-0.35, y, f"Ours − {lab}", ha="right", va="center", fontsize=18, color=INK)
        ax.text(15.1, y, f"{m:+.2f}  [{lo:+.2f}, {hi:+.2f}]".replace("-", "−"), ha="left", va="center", fontsize=18,
                color=col, fontweight="bold" if sig else "normal")
        out.append((b, m, lo, hi))
    ax.axvline(0, color=INK, lw=1.4)
    ax.set_xlim(-0.3, 15)
    ax.set_ylim(-0.6, len(items) - 0.4)
    ax.set_yticks([])
    ax.set_xticks([0, 2, 4, 6, 8, 10, 12, 14])
    ax.set_xlabel("Difference in PSNR inside the shadow (dB), paired bootstrap 95% CI")
    ax.tick_params(length=0)
    ax.grid(axis="x", color="#EEF0F2", lw=1)
    spines(ax, ("bottom",))
    fig.subplots_adjust(left=0.28, right=0.74, top=0.97, bottom=0.2)
    save(fig, "forest.png")
    return out


# ------------------------------------------------------------------ robustness (slide 17)
MASK_MODES = [("exact", "Exact"), ("erode7", "Eroded\n7 px"), ("dilate7", "Dilated\n7 px"), ("noisy", "Noisy"), ("estimated", "Estimated")]


def robustness2():
    plt = mpl()
    meths = [(OURS, "Ours", BLUE, "-"), ("robust", "Ours, mask-robust", BLUE, (0, (2, 2))), ("B1", "Classical relighting", GREY, "-"),
             ("B3", "ShadowFormer", MUTED, "-")]
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    xs = np.arange(len(MASK_MODES))
    vals = {}
    for m, lab, col, ls in meths:
        v = [iq_all(m, mode=mm)[0] for mm, _ in MASK_MODES]
        vals[m] = v
        ax.plot(xs, v, color=col, lw=2.6, ls=ls, marker="o", ms=6, mfc=col if ls == "-" else "white", mec=col, mew=2)
    ends = {OURS: ("Ours", BLUE), "robust": ("Ours, mask-robust", BLUE), "B1": ("Classical", GREY), "B3": ("ShadowFormer", GREY)}
    last = sorted(((vals[m][-1], m) for m in vals), reverse=True)
    ylab, prev = {}, None
    for v, m in last:                                    # de-overlap the end labels
        yy = v if prev is None else min(v, prev - 1.7)
        ylab[m], prev = yy, yy
    for m, (lab, col) in ends.items():
        ax.text(xs[-1] + 0.12, ylab[m], f"{lab} {vals[m][-1]:.1f}", color=col, fontsize=15, va="center",
                fontweight="bold" if m in (OURS, "robust") else "normal")
    ax.set_xticks(xs, [l for _, l in MASK_MODES])
    ax.set_ylabel("PSNR inside shadow (dB)")
    ax.set_xlim(-0.2, len(xs) - 1 + 2.45)
    ax.set_ylim(16, 46)
    ax.set_yticks([20, 30, 40])
    ax.tick_params(length=0)
    ax.grid(axis="y", color="#EEF0F2", lw=1)
    spines(ax, ("bottom",))
    fig.subplots_adjust(left=0.11, right=0.99, top=0.97, bottom=0.17)
    save(fig, "robust_masks.png")
    # dark shadows
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    items = [("Input", iq_all("B0", "test_hard")[0], LGREY), ("Classical", iq_all("B1", "test_hard")[0], LGREY),
             ("ShadowFormer", iq_all("B3", "test_hard")[0], LGREY), ("Ours", iq_all(OURS, "test_hard")[0], BLUE)]
    ys = np.arange(len(items))[::-1]
    for y, (lab, v, col) in zip(ys, items):
        ax.barh(y, v, height=0.6, color=col)
        ours = lab == "Ours"
        ax.text(v + 0.6, y, f"{v:.1f}", va="center", fontsize=17 if ours else 15, color=BLUE if ours else GREY,
                fontweight="bold" if ours else "normal")
        ax.text(-0.8, y, lab, va="center", ha="right", fontsize=15, color=BLUE if ours else INK, fontweight="bold" if ours else "normal")
    ax.set_xlim(0, 46)
    ax.axis("off")
    fig.subplots_adjust(left=0.36, right=0.97, top=0.98, bottom=0.02)
    save(fig, "robust_dark.png")
    return {m: [round(x, 2) for x in v] for m, v in vals.items()}, [(l, round(v, 2)) for l, v, _ in items]


# ------------------------------------------------------------------ efficiency scatter (slide 19)
def efficiency():
    plt = mpl()
    import torch  # noqa: F401  (ShadowFormer parameter count from the weights file, as in the deck)
    from make_story_deck import shadowformer_params
    tr = {r["name"]: r for r in rows("train_runs.csv")}
    rt = {r["method"]: r for r in rows("runtime.csv")}
    pts = [("ShadowFormer", shadowformer_params(), iq_all("B3")[0], float(rt["B3"]["ms"]), GREY),
           ("A1 spatial-only", int(tr["A1_lr4e-4_s0"]["params"]), iq_all("A1conv")[0], float(rt["A1"]["ms"]), GREY),
           ("A3 amp + phase", int(tr["A3_lr4e-4_s0"]["params"]), iq_all("A3conv")[0], float(rt["A3"]["ms"]), GREY),
           ("Ours", int(tr["A2_lr4e-4_s0"]["params"]), iq_all(OURS)[0], float(rt["A2"]["ms"]), BLUE)]
    fig, ax = plt.subplots(figsize=(7.8, 5.2))
    for lab, p, v, ms, col in pts:
        ax.scatter([p / 1e6], [v], s=ms * 22, color=col, alpha=0.28 if lab != "Ours" else 0.35, edgecolor=col, linewidth=2, zorder=2)
        ax.scatter([p / 1e6], [v], s=30, color=col, zorder=3)
    lab_pos = {"ShadowFormer": (11.4, 31.6, "center", "bottom"), "A1 spatial-only": (1.0, 37.2, "left", "top"),
               "A3 amp + phase": (2.7, 39.6, "left", "top"), "Ours": (2.5, 44.6, "left", "bottom")}
    for lab, p, v, ms, col in pts:
        x, y, ha, va = lab_pos[lab]
        ax.annotate(f"{lab}\n{v:.1f} dB · {ms:.0f} ms", (p / 1e6, v), xytext=(x, y), ha=ha, va=va, fontsize=15,
                    color=BLUE if lab == "Ours" else INK, fontweight="bold" if lab == "Ours" else "normal",
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=1) if lab != "ShadowFormer" else None)
    ax.set_xscale("log")
    ax.set_xlim(0.9, 25)
    ax.set_xticks([1, 2, 5, 10, 20], ["1M", "2M", "5M", "10M", "20M"])
    ax.minorticks_off()
    ax.set_ylim(26, 47)
    ax.set_yticks([30, 35, 40, 45])
    ax.set_xlabel("Parameters (log scale)")
    ax.set_ylabel("PSNR inside shadow (dB)")
    ax.tick_params(length=0)
    ax.grid(color="#EEF0F2", lw=1)
    spines(ax, ("bottom", "left"))
    ax.text(0.98, 0.96, "bubble size: ms per 640×360 frame", transform=ax.transAxes, ha="right", va="top", fontsize=14, color=GREY)
    fig.subplots_adjust(left=0.11, right=0.98, top=0.97, bottom=0.13)
    save(fig, "efficiency.png")
    return pts


# ------------------------------------------------------------------ journey (slide 16), redrawn at slide size
def journey2():
    plt = mpl()
    steps = [("Input", mean_psnr_in("B0")), ("Classical\nrelighting", mean_psnr_in("B1")),
             ("4.8k iters", mean_psnr_in("A3")), ("20k iters", mean_psnr_in("A3long")),
             ("50k, clip,\nwarm-up", mean_psnr_in("A3clip50")), ("+ realistic\nshadows", mean_psnr_in("A3conv")),
             ("Amplitude\nonly", mean_psnr_in(OURS))]
    fig, ax = plt.subplots(figsize=(7.7, 4.9))
    n, w = len(steps), 0.72
    for i, (lab, v) in enumerate(steps):
        last = i == n - 1
        col = BLUE if last else (MUTED if i < 2 else GREY)
        ax.plot([i - w / 2, i + w / 2], [v, v], color=col, lw=5 if last else 4, solid_capstyle="butt", zorder=3)
        if i:
            ax.plot([i - 1 + w / 2, i - w / 2], [steps[i - 1][1], v], color=LGREY, lw=1.5, zorder=2)
        ax.text(i, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=19 if last else 16, fontweight="bold", color=col)
        ax.text(i, 13.2, lab, ha="center", va="top", fontsize=14, color=BLUE if last else INK, fontweight="bold" if last else "normal")
    ax.set_xlim(-0.55, n - 0.45)
    ax.set_ylim(6.5, 46.5)
    ax.axis("off")
    ax.text(-0.5, 46.3, "Test PSNR inside shadow (dB); learned models: mean of 3 seeds", fontsize=14, color=GREY, va="top")
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    save(fig, "journey2.png")
    return steps


# ------------------------------------------------------------------ what else we tested (slide after the journey)
def also_tested():
    """Four small multiples, each spanning the same 2 dB so effect sizes compare across panels.
    a) window size, b) 50%-overlap windows: A3 at 4,800 iterations, test PSNR inside shadow, mean +- std over 3 seeds.
    c) held-out shadow type: A3 (seed 0) trained on all types vs trained without that type, test images of that type.
    d) learning-rate sweep: val PSNR inside shadow at 4,800 iterations, seed 0, A1 / A2 / A3."""
    plt = mpl()
    iq = rows("image_quality.csv")
    tr = {r["name"]: r for r in rows("train_runs.csv")}

    def seeds(m, types="all"):
        v = [float(r["psnr_in"]) for r in iq if r["method"] == m and r["split"] == "test" and r["mask_mode"] == "exact" and r["types"] == types]
        return float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, len(v)

    iters = {int(tr[f"{m}_lr4e-4_s0"]["iters"]) for m in ("A3", "A3w16", "A3w64", "A3wglobal", "A3ov", "A3notree")}
    assert len(iters) == 1, iters
    win = [("16", seeds("A3w16")), ("32", seeds("A3")), ("64", seeds("A3w64")), ("Global", seeds("A3wglobal"))]
    ov = [("None", seeds("A3")), ("50%", seeds("A3ov"))]
    types = ["tree", "pole", "vehicle"]
    ho = [(t, seeds("A3", t)[0], seeds(f"A3no{t}", t)[0]) for t in types]
    lrs = [1e-4, 2e-4, 4e-4]
    sweep = {v: [float(tr[f"{v}_lr{lr:.0e}_s0".replace("e-0", "e-")]["val_psnr_in"]) for lr in lrs] for v in ("A1", "A2", "A3")}

    fig, axs = plt.subplots(1, 4, figsize=(11.75, 3.85), gridspec_kw={"width_ratios": [1.25, 0.75, 1.15, 1.1], "wspace": 0.42})
    span = 2.0

    def frame(ax, title, vals, ylab=None):
        mid = (max(vals) + min(vals)) / 2
        ax.set_ylim(mid - span / 2, mid + span / 2)
        ax.yaxis.set_major_locator(plt.MultipleLocator(0.5))
        ax.set_title(title, fontsize=17, fontweight="bold", color=INK, loc="left", pad=10)
        ax.grid(axis="y", color="#EEF0F2", lw=1)
        ax.tick_params(length=0)
        spines(ax, ("bottom",))
        if ylab:
            ax.set_ylabel(ylab, fontsize=14, color=GREY)

    def dots(ax, items, hi=None):
        for i, (lab, (m, sd, n)) in enumerate(items):
            col = BLUE if lab == hi else GREY
            ax.errorbar([i], [m], yerr=[sd], fmt="o", color=col, ms=10, elinewidth=2.5, capsize=0, zorder=3)
        ax.set_xticks(range(len(items)))
        ax.set_xticklabels([l for l, _ in items])
        ax.set_xlim(-0.6, len(items) - 0.4)

    ax = axs[0]
    dots(ax, win, hi="32")
    frame(ax, "Window size", [m for _, (m, _, _) in win], "Test PSNR in shadow (dB)")
    ax = axs[1]
    dots(ax, ov, hi="None")
    frame(ax, "Overlap", [m for _, (m, _, _) in ov])
    ax = axs[2]
    for i, (t, a, h) in enumerate(ho):
        ax.plot([i - 0.17, i + 0.17], [a, h], color=LGREY, lw=1.5, zorder=2)
        ax.plot([i - 0.17], [a], "o", color=GREY, ms=10, mec="white", mew=1.5, zorder=3)
        ax.plot([i + 0.17], [h], "o", color=BLUE, ms=10, mec="white", mew=1.5, zorder=3)
    ax.set_xticks(range(3))
    ax.set_xticklabels([t.capitalize() for t in types])
    ax.set_xlim(-0.6, 2.6)
    frame(ax, "Unseen shadow type", [v for _, a, h in ho for v in (a, h)])
    ax.plot([], [], "o", color=GREY, ms=9, label="seen")
    ax.plot([], [], "o", color=BLUE, ms=9, label="held out")
    ax.legend(loc="lower right", frameon=False, fontsize=14, handletextpad=0.1, borderaxespad=0.1)
    ax = axs[3]
    cols = {"A1": MUTED, "A2": BLUE, "A3": GREY}
    for v, ys in sweep.items():
        ax.plot(range(3), ys, "-o", color=cols[v], lw=2.2, ms=8, mec="white", mew=1.2, zorder=3 if v == "A2" else 2)
        ax.text(2.12, ys[-1] + {"A1": 0.0, "A2": -0.1, "A3": 0.1}[v], v, color=cols[v], fontsize=14, fontweight="bold", va="center")
    ax.set_xticks(range(3))
    ax.set_xticklabels(["1e-4", "2e-4", "4e-4"])
    ax.set_xlim(-0.3, 2.55)
    frame(ax, "Learning rate", [v for ys in sweep.values() for v in ys], "Val PSNR in shadow (dB)")
    fig.subplots_adjust(left=0.075, right=0.995, top=0.88, bottom=0.1)
    save(fig, "also_tested.png")
    return {"iters": iters.pop(), "win": win, "overlap": ov, "heldout": ho, "lr": lrs, "sweep": sweep}


# ------------------------------------------------------------------ backup: fixed-percentile and hardest examples
def _labelled(img, text_, size=(640, 360)):
    im = img.resize(size, Image.LANCZOS)
    d = ImageDraw.Draw(im)
    f = font(58)
    tw = d.textlength(text_, font=f)
    d.rounded_rectangle([10, 10, 10 + tw + 24, 82], 10, fill=(23, 26, 30))
    d.text((22, 14), text_, font=f, fill="white")
    return im


def example_rows(stems, path):
    pis = {k: per_image(k) for k in ("B0_s0", "B1_s0", "B3_s0", f"{OURS}_s0")}
    srcs = [("B0_s0", lambda s: os.path.join(SYN, "test", "shadow", s + ".png")),
            ("B1_s0", lambda s: os.path.join(ROOT, "runs", "outputs", "B1_s0", "test", s + ".png")),
            ("B3_s0", lambda s: os.path.join(ROOT, "runs", "outputs", "B3_s0", "test", s + ".png")),
            (f"{OURS}_s0", lambda s: os.path.join(ROOT, "runs", "outputs", f"{OURS}_s0", "test", s + ".png")),
            (None, lambda s: os.path.join(SYN, "test", "clean", s + ".png"))]
    cw, chh, gap = 640, 360, 14
    can = Image.new("RGB", (5 * cw + 4 * gap, len(stems) * chh + (len(stems) - 1) * gap), "white")
    for i, s in enumerate(stems):
        for j, (k, f) in enumerate(srcs):
            im = Image.open(f(s)).convert("RGB")
            im = _labelled(im, f"{pis[k][s]:.1f} dB") if k else im.resize((cw, chh), Image.LANCZOS)
            can.paste(im, (j * (cw + gap), i * (chh + gap)))
    can.save(path, quality=93)


def examples():
    pi = per_image(f"{OURS}_s0")
    st = sorted(pi, key=lambda s: pi[s])
    have = lambda s: all(os.path.exists(os.path.join(ROOT, "runs", "outputs", t, "test", s + ".png")) for t in ("B1_s0", "B3_s0"))
    q = [st[min(len(st) - 1, int(round(p * (len(st) - 1))))] for p in (0.2, 0.4, 0.6, 0.8)]
    hard = [s for s in st if have(s)][:3]
    assert all(have(s) for s in q)
    example_rows(q, os.path.join(OUT, "typical_rows.jpg"))
    example_rows(hard, os.path.join(OUT, "hardest_rows.jpg"))
    return dict(percentile=[(s, round(pi[s], 2)) for s in q], hardest=[(s, round(pi[s], 2)) for s in hard])


# ------------------------------------------------------------------ real road grid with road-restricted masks (backup)
REAL_PICKS_FILE = os.path.join(OUT, "real_picks.json")


def grid_real2():
    picks = json.load(open(REAL_PICKS_FILE))["grid"]
    cw, ch = 1230, 443
    from story_figures import header_grid
    cells = []
    for n in picks:
        rel = n[:-3] + "png"
        raw = load(os.path.join(CUL, n), (cw, ch))
        m = np.asarray(Image.open(os.path.join(ROOT, "runs", "culane_out", "_masks", "silt_road", rel)).resize((cw, ch), Image.BILINEAR)) / 255.0
        a = np.asarray(raw, np.float64)
        ov = a * (1 - 0.65 * m[..., None]) + np.array([43, 123, 214]) * 0.65 * m[..., None]
        cells.append([raw, Image.fromarray(ov.astype(np.uint8)),
                      load(os.path.join(ROOT, "runs", "culane_out", "robust_roadsilt_s0", rel), (cw, ch))])
    header_grid(cells, ["Input", "Road shadow map", "Ours, mask-robust"], cw, ch, gap=20, hh=130, fs=84,
                path=os.path.join(OUT, "grid_real2.png"))
    return picks


def unet_small():
    """The U-Net sketch of story_figures.unet_simple, redrawn at 6.6 x 3.1 in with 15-16 pt labels."""
    plt = mpl()
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    fig, ax = plt.subplots(figsize=(6.6, 3.1))
    ax.set_xlim(0, 20.6)
    ax.set_ylim(-0.6, -0.6 + 20.6 * 3.1 / 6.6)   # equal aspect, so the dots are circles
    ax.axis("off")
    enc = [(1.5, 5.0, 3.6), (3.15, 4.2, 2.6), (4.8, 3.4, 1.8), (6.45, 2.7, 1.2)]
    bott = (8.1, 2.1, 0.8)
    dec = [(9.75, 2.7, 1.2), (11.4, 3.4, 1.8), (13.05, 4.2, 2.6), (14.7, 5.0, 3.6)]
    w = 0.95
    for x, y, h in enc + dec + [bott]:
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.16",
                                    fc=BLUE if (x, y, h) == bott else LGREY, ec="none"))
    chain = enc + [bott] + dec
    for (x0, y0, _), (x1, y1, _) in zip(chain[:-1], chain[1:]):
        ax.add_patch(FancyArrowPatch((x0 + w / 2 + 0.08, y0), (x1 - w / 2 - 0.08, y1), arrowstyle="-|>", mutation_scale=9, color=GREY, lw=1.2))
    for (x0, y0, h0), (x1, _, _) in zip(enc, dec[::-1]):
        yy = y0 + h0 / 2 - 0.25
        ax.add_patch(FancyArrowPatch((x0 + w / 2 + 0.08, yy), (x1 - w / 2 - 0.08, yy), arrowstyle="-|>", mutation_scale=8, color=MUTED,
                                     lw=1, ls=(0, (4, 3))))
    ax.add_patch(plt.Circle((1.5, 2.45), 0.28, color=INK))
    ax.text(0.5, 1.85, "small shadows", ha="left", va="top", fontsize=15, color=INK)
    ax.add_patch(plt.Circle((8.1, 0.75), 0.55, color=INK))
    ax.text(8.95, 0.75, "big shadows", ha="left", va="center", fontsize=15, color=INK)
    ty = 7.75
    ax.text(0.15, ty, "Input", fontsize=16, fontweight="bold", color=INK, va="center")
    ax.add_patch(FancyArrowPatch((2.0, ty), (15.85, ty), arrowstyle="-|>", mutation_scale=12, color=AMBER, lw=2.2))
    ax.add_patch(FancyArrowPatch((14.7 + w / 2 + 0.1, 5.3), (16.25, ty - 0.45), arrowstyle="-|>", mutation_scale=12, color=BLUE, lw=2.2,
                                 connectionstyle="arc3,rad=0.3"))
    ax.text(15.6, 4.6, "correction", ha="left", fontsize=15, fontweight="bold", color=BLUE)
    ax.add_patch(plt.Circle((16.3, ty), 0.42, fc="white", ec=INK, lw=1.8, zorder=4))
    ax.text(16.3, ty - 0.03, "+", ha="center", va="center", fontsize=18, fontweight="bold", color=INK, zorder=5)
    ax.add_patch(FancyArrowPatch((16.75, ty), (17.95, ty), arrowstyle="-|>", mutation_scale=12, color=INK, lw=1.8))  # noqa
    ax.text(18.15, ty, "Output", fontsize=16, fontweight="bold", color=INK, ha="left", va="center")
    fig.subplots_adjust(0, 0, 1, 1)
    save(fig, "unet_small.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    only = set(a.only.split(",")) - {""}
    todo = ["phantom_panels", "roads_clean", "why_fourier2", "oracle2", "grid_zoom", "forest", "robustness2", "efficiency",
            "journey2", "also_tested", "examples", "grid_real2", "unet_small"]
    info = {}
    log = os.path.join(OUT, "figures2_info.json")
    if os.path.exists(log):
        info = json.load(open(log))
    for name in todo:
        if only and name not in only:
            continue
        r = globals()[name]()
        info[name] = r
        print(name, "done", r)
    json.dump(info, open(log, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
