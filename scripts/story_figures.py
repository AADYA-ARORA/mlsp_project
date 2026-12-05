"""Figures for the story deck (results/figures/final/). Every number is read from results/*.csv / *.json.

Image figures carry column headers only. Example selection rules are written to results/figures/final/selection.md.
Usage: python scripts/story_figures.py [--only name,name]
"""
import argparse
import csv
import json
import os
import shutil
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "results", "figures", "final")
RES = os.path.join(ROOT, "results")
SYN = os.path.join(ROOT, "data", "raw", "osr_synth")
CUL = os.path.join(ROOT, "data", "raw", "culane")
FONT_DIR = "/mnt/store/aarora24/mlsp_shadow/lo/opt/libreoffice26.2/share/fonts/truetype"
BOLD, REG = os.path.join(FONT_DIR, "Carlito-Bold.ttf"), os.path.join(FONT_DIR, "Carlito-Regular.ttf")
INK, BLUE, AMBER, GREY, LGREY = "#171A1E", "#2B7BD6", "#F2B705", "#8A9099", "#C9CDD2"
RED, GREEN = (226, 54, 54), (46, 204, 113)
OURS = "A2conv"          # final_selection.json["ours"]

# Fixed picks (rules in selection.md; candidates listed by the rule, final pick by eye among them)
PHANTOM = ("baeb1657-6169cccd", "test_hard")
GRID_SYN = [("c767ad39-1c9a5ce2", "vehicle"), ("c90b5398-63556b1c", "pole"),
            ("c0f978fa-0651fdd0", "tree"), ("b2694461-db4f4470", "tree")]
GRID_REAL = ["driver_100_30frame/05251459_0427.MP4/00600.jpg", "driver_100_30frame/05251459_0427.MP4/03300.jpg",
             "driver_100_30frame/05251520_0434.MP4/03240.jpg"]
ROADS = ["driver_193_90frame/06051129_0637.MP4/04590.jpg", "driver_193_90frame/06050900_0592.MP4/05220.jpg",
         "driver_100_30frame/05250510_0307.MP4/00420.jpg", "driver_100_30frame/05251520_0434.MP4/01110.jpg"]


def font(size, bold=True):
    return ImageFont.truetype(BOLD if bold else REG, size)


def rows(name):
    return list(csv.DictReader(open(os.path.join(RES, name))))


def mean_psnr_in(method, split="test", mode="exact"):
    v = [float(r["psnr_in"]) for r in rows("image_quality.csv")
         if r["method"] == method and r["split"] == split and r["mask_mode"] == mode and r["types"] == "all"]
    assert v, (method, split)
    return float(np.mean(v))


def per_image(tag, split):
    return {r["stem"]: float(r["psnr_in"]) for r in csv.DictReader(open(os.path.join(RES, "per_image", f"{tag}_{split}.csv")))}


def load(p, size=None):
    im = Image.open(p).convert("RGB")
    return im.resize(size, Image.LANCZOS) if size else im


def header_grid(cells, headers, cw, ch, gap=24, hh=120, fs=72, bg=(255, 255, 255), fg=INK, path=None):
    """cells: list of rows, each a list of PIL images (already cw x ch). Column headers above, left-aligned."""
    nr, nc = len(cells), len(headers)
    W = nc * cw + (nc - 1) * gap
    H = hh + nr * ch + (nr - 1) * gap
    c = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(c)
    for j, h in enumerate(headers):
        col = BLUE if h.startswith("Ours") or h.startswith("After") else fg
        d.text((j * (cw + gap), hh - 28), h, font=font(fs), fill=col, anchor="ls")
    for i, r in enumerate(cells):
        for j, im in enumerate(r):
            c.paste(im, (j * (cw + gap), hh + i * (ch + gap)))
    c.save(path, dpi=(300, 300)) if path.endswith(".png") else c.save(path, quality=95, dpi=(300, 300))
    return c


# ------------------------------------------------------------------ phantom
def phantom():
    from eval import det_metrics as D
    from eval.run_yolop import gt_vehicles, stem_map
    s, sp = PHANTOM
    labs = stem_map(os.path.join(ROOT, "data/raw/bdd100k/dronefreak_BDD100K/data/labels/100k/val"), [".json"])
    mask = np.asarray(Image.open(os.path.join(SYN, sp, "mask", s + ".png"))) / 255.0
    gt = gt_vehicles(labs[s], 0.5, 0.5)
    W, H = 1920, 1080
    sc = W / 640
    panels = []
    for meth, src in (("shadowed", os.path.join(SYN, sp, "shadow", s + ".png")),
                      (f"{OURS}_s0", os.path.join(ROOT, "runs", "outputs", f"{OURS}_s0", sp, s + ".png"))):
        im = load(src, (W, H))
        d = ImageDraw.Draw(im)
        o = np.load(os.path.join(ROOT, "runs", "yolop_pred", meth, "synth_" + sp, s + ".npz"))["det_op"]
        o = o[o[:, 4] >= 0.25]
        r = D.per_image_shadow_errors(o[:, :4], o[:, 4], gt, mask)
        n_ph = 0
        for b in o:
            ph = D.per_image_shadow_errors(b[None, :4], b[None, 4], gt, mask)["phantoms"]
            box = [b[0] * sc, b[1] * sc, b[2] * sc, b[3] * sc]
            if ph:
                n_ph += 1
                pad = 12
                d.rectangle([box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad], outline=RED, width=12)
            elif meth == "shadowed":
                d.rectangle(box, outline=(255, 255, 255), width=4)
            else:
                d.rectangle(box, outline=GREEN, width=5)
        panels.append(im)
        print("phantom", meth, r, "phantom boxes drawn", n_ph)
    panels[0].save(os.path.join(OUT, "phantom_input.png"))
    header_grid([panels], ["What the car sees", "After our removal"], W, H, gap=40, hh=150, fs=96,
                path=os.path.join(OUT, "phantom_before_after.png"))


# ------------------------------------------------------------------ grids
def shadow_map(p, size):
    m = np.asarray(Image.open(p).convert("L"))
    return Image.fromarray(m).convert("RGB").resize(size, Image.LANCZOS)


def grid_synthetic():
    cw, ch = 960, 540
    cells = []
    for s, _ in GRID_SYN:
        cells.append([load(os.path.join(SYN, "test", "shadow", s + ".png"), (cw, ch)),
                      shadow_map(os.path.join(SYN, "test", "mask", s + ".png"), (cw, ch)),
                      load(os.path.join(ROOT, "runs", "outputs", f"{OURS}_s0", "test", s + ".png"), (cw, ch)),
                      load(os.path.join(SYN, "test", "clean", s + ".png"), (cw, ch))])
    header_grid(cells, ["Input", "Shadow map", "Ours", "Ground truth"], cw, ch, gap=20, hh=110, fs=72,
                path=os.path.join(OUT, "grid_synthetic.png"))


def grid_real():
    cw, ch = 1230, 443
    cells = []
    for n in GRID_REAL:
        cells.append([load(os.path.join(CUL, n), (cw, ch)),
                      shadow_map(os.path.join(ROOT, "runs", "culane_out", "_masks", "silt", n[:-3] + "png"), (cw, ch)),
                      load(os.path.join(ROOT, "runs", "culane_out", "robust_silt_s0", n[:-3] + "png"), (cw, ch))])
    header_grid(cells, ["Input", "Shadow map", "Ours"], cw, ch, gap=20, hh=110, fs=72,
                path=os.path.join(OUT, "grid_real.png"))


def roads():
    for i, n in enumerate(ROADS):   # tree avenue, overpass, wall/building, van + trees
        shutil.copyfile(os.path.join(CUL, n), os.path.join(OUT, f"roads_{i + 1}.jpg"))


# ------------------------------------------------------------------ charts
def mpl():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager
    import matplotlib.pyplot as plt
    for f in (BOLD, REG):
        font_manager.fontManager.addfont(f)
    plt.rcParams.update({"font.family": "Carlito", "font.size": 26, "axes.edgecolor": GREY, "axes.linewidth": 1.5,
                         "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK, "savefig.dpi": 220,
                         "svg.fonttype": "none"})
    return plt


def clean_axes(ax, left=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if not left:
        ax.spines["left"].set_visible(False)


def oracle():
    plt = mpl()
    r = rows("oracle_windows.csv")
    xs = np.arange(len(r))
    amp = [float(x["amp_in"]) for x in r]
    ph = [float(x["phase_in"]) for x in r]
    sh = float(r[0]["shadowed_in"])
    labels = [x["window"] + (" px" if x["window"] != "global" else "") for x in r]
    labels = [l if l == "global" else l.replace(" px", "") for l in labels]
    fig, ax = plt.subplots(figsize=(16, 8.2))
    ax.plot([-0.4, len(r) - 1 + 0.1], [sh, sh], color=LGREY, lw=3, ls=(0, (6, 5)), zorder=1)
    ax.plot(xs, ph, color=GREY, lw=6, marker="o", ms=16, zorder=2)
    ax.plot(xs, amp, color=BLUE, lw=7, marker="o", ms=18, zorder=3)
    ax.text(xs[0] - 0.12, amp[0] + 1.1, f"{amp[0]:.1f}", fontsize=50, fontweight="bold", color=BLUE, ha="left", va="bottom")
    ax.text(xs[0] - 0.12, ph[0] - 1.6, f"{ph[0]:.1f}", fontsize=50, fontweight="bold", color=GREY, ha="left", va="top")
    ax.text(xs[-1] + 0.15, amp[-1] + 0.4, "Fix amplitude only", fontsize=30, fontweight="bold", color=BLUE, ha="left", va="bottom")
    ax.text(xs[-1] + 0.15, ph[-1] - 0.4, "Fix phase only", fontsize=30, fontweight="bold", color=GREY, ha="left", va="top")
    ax.text(xs[-1] + 0.15, sh, "Shadowed input", fontsize=26, color=GREY, ha="left", va="center")
    ax.set_xticks(xs, labels, fontsize=28)
    ax.set_xlim(-0.4, len(xs) - 1 + 1.9)
    ax.set_ylim(14, 46)
    ax.set_yticks([20, 30, 40])
    ax.tick_params(axis="y", labelsize=28, length=0)
    ax.tick_params(axis="x", length=0, pad=12)
    ax.set_xlabel("Window size (pixels)", fontsize=30, labelpad=14)
    ax.set_ylabel("PSNR in shadow (dB)", fontsize=30, labelpad=14)
    clean_axes(ax)
    ax.spines["left"].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "oracle.png"), transparent=False, facecolor="white")
    plt.close(fig)
    return amp[0], ph[0]


def journey():
    plt = mpl()
    steps = [("Input", mean_psnr_in("B0")),
             ("Classical\nrelighting", mean_psnr_in("B1")),
             ("First model\n(4.8k iterations)", mean_psnr_in("A3")),
             ("Longer\ntraining", mean_psnr_in("A3long")),
             ("+ clipping,\nwarm-up, 50k", mean_psnr_in("A3clip50")),
             ("+ more shadow\ntypes", mean_psnr_in("A3conv")),
             ("Amplitude\nonly", mean_psnr_in(OURS))]
    tr = {r["name"]: float(r["val_psnr_in"]) for r in rows("train_runs.csv")}
    sel = json.load(open(os.path.join(RES, "final_selection.json")))
    dead = {3: ("RGB-gain head", tr["R2gain_A2_20k_lr4e-4_s0"] - tr["R1_A2_20k_lr4e-4_s0"]),
            4: ("Larger model", tr["R2Lc_A2_20k_lr4e-4_s0"] - tr["R2clip_A2_20k_lr4e-4_s0"]),
            5: ("Phase edits", sel["val_means"]["A3"] - sel["val_means"]["A2"])}
    fig, ax = plt.subplots(figsize=(20, 9.6))
    n = len(steps)
    w = 0.78
    for i, (lab, v) in enumerate(steps):
        last = i == n - 1
        col = BLUE if last else (GREY if i < 2 else "#5E6670")
        ax.plot([i - w / 2, i + w / 2], [v, v], color=col, lw=9 if last else 7, solid_capstyle="butt", zorder=3)
        if i > 0:
            pv = steps[i - 1][1]
            ax.plot([i - 1 + w / 2, i - w / 2], [pv, v], color=LGREY, lw=3, zorder=2)
        ax.text(i, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=56 if last else 40, fontweight="bold", color=col)
        ax.text(i, 11.2, lab, ha="center", va="top", fontsize=25, color=BLUE if last else INK, fontweight="bold" if last else "normal")
    # plateau marker on the first model
    i = 2
    ax.annotate("", xy=(i + 0.38, steps[i][1] - 2.2), xytext=(i - 0.38, steps[i][1] - 2.2),
                arrowprops=dict(arrowstyle="-", color=AMBER, lw=5))
    ax.text(i, steps[i][1] - 3.0, "plateau", ha="center", va="top", fontsize=30, color="#B58800", fontweight="bold")
    # dead ends (validation deltas) as faint grey branches going down
    for i, (lab, dv) in dead.items():
        v = steps[i][1]
        x0, x1 = i + 0.12, i + 0.42
        y1 = v - 7.5
        ax.plot([x0, x1], [v - 0.2, y1], color=LGREY, lw=3, ls=(0, (4, 4)), zorder=1)
        ax.plot([x1], [y1], marker="x", color=LGREY, ms=16, mew=4)
        ax.text(x1 + 0.08, y1 - 0.2, f"{lab}\n{dv:+.1f} dB", ha="left", va="center", fontsize=22, color=GREY)
    ax.set_xlim(-0.6, n - 0.2)
    ax.set_ylim(11, 47.5)
    ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.12)
    fig.savefig(os.path.join(OUT, "journey.png"), facecolor="white")
    plt.close(fig)
    return steps, dead


def sota():
    plt = mpl()
    items = [("Input", mean_psnr_in("B0")), ("Classical relighting", mean_psnr_in("B1")),
             ("ShadowFormer", mean_psnr_in("B3")), ("Ours", mean_psnr_in(OURS))]
    fig, ax = plt.subplots(figsize=(16, 7.6))
    ys = np.arange(len(items))[::-1]
    for y, (lab, v) in zip(ys, items):
        ours = lab == "Ours"
        ax.barh(y, v, height=0.62, color=BLUE if ours else LGREY)
        ax.text(v + 0.6, y, f"{v:.1f}", va="center", ha="left", fontsize=54 if ours else 40, fontweight="bold",
                color=BLUE if ours else GREY)
        ax.text(-0.8, y, lab, va="center", ha="right", fontsize=34, fontweight="bold" if ours else "normal",
                color=BLUE if ours else INK)
    ax.set_xlim(0, 50)
    ax.set_ylim(-0.6, len(items) - 0.4)
    ax.axis("off")
    fig.subplots_adjust(left=0.28, right=0.98, top=0.97, bottom=0.03)
    fig.savefig(os.path.join(OUT, "sota.png"), facecolor="white")
    plt.close(fig)
    return items


def why_fourier():
    plt = mpl()
    # rule: over the 4 grid_synthetic images, the 32x32 window (stride 8) fully inside the shadow core (mask >= 0.95)
    # with the most texture (pixel std) in the clean image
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
    sh = np.asarray(Image.open(os.path.join(SYN, "test", "shadow", s + ".png")).convert("L"), np.float64) / 255
    cl = np.asarray(Image.open(os.path.join(SYN, "test", "clean", s + ".png")).convert("L"), np.float64) / 255
    ou = np.asarray(Image.open(os.path.join(ROOT, "runs", "outputs", f"{OURS}_s0", "test", s + ".png")).convert("L"), np.float64) / 255
    # road patch around it (16:9 crop, 6x the window)
    pw, ph = 288, 162
    px = int(np.clip(bx + 16 - pw / 2, 0, 640 - pw))
    py = int(np.clip(by + 16 - ph / 2, 0, 360 - ph))
    rgb = np.asarray(Image.open(os.path.join(SYN, "test", "shadow", s + ".png")).convert("RGB"))
    patch = rgb[py:py + ph, px:px + pw]
    wins = {"Shadowed": sh, "Ours": ou, "Clean": cl}
    amps, phs, ims = {}, {}, {}
    for k, im in wins.items():
        w = im[by:by + 32, bx:bx + 32]
        F = np.fft.fftshift(np.fft.fft2(w))
        amps[k], phs[k], ims[k] = np.log1p(np.abs(F)), np.angle(F), w
    # the 16 strongest non-DC frequencies of the clean window (rfft half-plane, so no conjugate duplicates)
    Fc = np.fft.rfft2(ims["Clean"])
    mag = np.abs(Fc).ravel()
    mag[0] = -1
    idx = np.argsort(-mag)[:16]
    spec = {k: np.fft.rfft2(ims[k]).ravel()[idx] for k in wins}
    fig = plt.figure(figsize=(22, 10.5))
    gs = fig.add_gridspec(2, 5, width_ratios=[2.25, 0.32, 1, 1, 1], height_ratios=[1, 1.05], wspace=0.08, hspace=0.32,
                          left=0.01, right=0.99, top=0.90, bottom=0.03)
    ax = fig.add_subplot(gs[:, 0])
    ax.imshow(patch, interpolation="lanczos")
    ax.add_patch(plt.Rectangle((bx - px - 0.5, by - py - 0.5), 32, 32, fill=False, ec=AMBER, lw=6))
    ax.set_title("Road patch", loc="left", fontsize=40, fontweight="bold", color=INK, pad=18)
    ax.axis("off")
    axa = fig.add_subplot(gs[:, 1])
    axa.axis("off")
    axa.annotate("", xy=(0.95, 0.5), xytext=(0.05, 0.5), xycoords="axes fraction",
                 arrowprops=dict(arrowstyle="-|>,head_width=0.6,head_length=1.0", color=GREY, lw=5))
    cols = {"Shadowed": "#5E6670", "Ours": BLUE, "Clean": INK}
    for j, k in enumerate(wins):
        a0 = fig.add_subplot(gs[0, 2 + j])
        a0.imshow(ims[k], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        a0.set_title(k, loc="left", fontsize=40, fontweight="bold", color=BLUE if k == "Ours" else INK, pad=18)
        a0.axis("off")
    sub = gs[1, 2:].subgridspec(1, 2, wspace=0.28)
    x = np.arange(1, len(idx) + 1)
    for j, (title, f) in enumerate((("Amplitude", np.abs), ("Phase", np.angle))):
        a = fig.add_subplot(sub[0, j])
        a.plot(x, f(spec["Clean"]), color=LGREY, lw=9, solid_capstyle="round", zorder=1)
        a.plot(x, f(spec["Shadowed"]), "o", color="#5E6670", ms=11, zorder=2)
        a.plot(x, f(spec["Ours"]), "o", color=BLUE, ms=11, zorder=3)
        a.set_title(title, loc="left", fontsize=36, fontweight="bold", color=INK, pad=12)
        a.set_xticks([])
        a.tick_params(axis="y", labelsize=22, length=0)
        if title == "Phase":
            a.set_yticks([-3, 0, 3])
        else:
            a.set_ylim(0, None)
            a.set_yticks([])
        clean_axes(a)
        a.spines["left"].set_visible(title == "Phase")
        a.spines["bottom"].set_color(LGREY)
    fig.text(0.985, 0.005, "", ha="right")
    fig.savefig(os.path.join(OUT, "why_fourier.png"), facecolor="white")
    plt.close(fig)
    # phase check for the notes
    dphi = {k: float(np.abs(np.angle(np.exp(1j * (phs[k] - phs["Clean"])))).mean()) for k in ("Shadowed", "Ours")}
    damp = {k: float(np.abs(amps[k] - amps["Clean"]).mean()) for k in ("Shadowed", "Ours")}
    return dict(stem=s, window=(int(by), int(bx)), mean_abs_phase_diff=dphi, mean_abs_logamp_diff=damp)


def unet_simple():
    plt = mpl()
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig, ax = plt.subplots(figsize=(18, 8.4))
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 8.4)
    ax.axis("off")
    # (x, centre y, height): feature maps shrink as the network goes down (coarser scale = bigger shadows)
    enc = [(1.5, 5.0, 3.6), (3.15, 4.2, 2.6), (4.8, 3.4, 1.8), (6.45, 2.7, 1.2)]
    bott = (8.1, 2.1, 0.8)
    dec = [(9.75, 2.7, 1.2), (11.4, 3.4, 1.8), (13.05, 4.2, 2.6), (14.7, 5.0, 3.6)]
    w = 0.95

    def block(x, y, h, col):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.16", fc=col, ec="none"))

    for x, y, h in enc + dec:
        block(x, y, h, LGREY)
    block(*bott, BLUE)
    chain = enc + [bott] + dec
    for (x0, y0, h0), (x1, y1, h1) in zip(chain[:-1], chain[1:]):
        ax.add_patch(FancyArrowPatch((x0 + w / 2 + 0.08, y0), (x1 - w / 2 - 0.08, y1), arrowstyle="-|>",
                                     mutation_scale=26, color=GREY, lw=3))
    # skip connections, drawn just under the top of each encoder block
    for (x0, y0, h0), (x1, y1, h1) in zip(enc, dec[::-1]):
        yy = y0 + h0 / 2 - 0.25
        ax.add_patch(FancyArrowPatch((x0 + w / 2 + 0.08, yy), (x1 - w / 2 - 0.08, yy), arrowstyle="-|>",
                                     mutation_scale=22, color=LGREY, lw=2.5, ls=(0, (5, 4))))
    # scale cues
    ax.add_patch(plt.Circle((1.5, 2.45), 0.28, color=INK))
    ax.text(1.5, 1.75, "small shadows", ha="center", va="top", fontsize=28, color=INK)
    ax.add_patch(plt.Circle((8.1, 0.85), 0.62, color=INK))
    ax.text(8.95, 0.85, "big shadows", ha="left", va="center", fontsize=28, color=INK)
    # residual: input --------> (+) -> output, correction from the last decoder block
    ty = 7.7
    ax.text(0.2, ty, "Input", fontsize=32, fontweight="bold", color=INK, va="center")
    ax.add_patch(FancyArrowPatch((1.35, ty), (15.85, ty), arrowstyle="-|>", mutation_scale=30, color=AMBER, lw=5))
    ax.add_patch(FancyArrowPatch((14.7 + w / 2 + 0.1, 5.3), (16.25, ty - 0.45), arrowstyle="-|>", mutation_scale=30,
                                 color=BLUE, lw=5, connectionstyle="arc3,rad=0.3"))
    ax.text(15.95, 5.2, "correction", ha="left", fontsize=32, fontweight="bold", color=BLUE)
    ax.add_patch(plt.Circle((16.3, ty), 0.42, fc="white", ec=INK, lw=4, zorder=4))
    ax.text(16.3, ty - 0.03, "+", ha="center", va="center", fontsize=46, fontweight="bold", color=INK, zorder=5)
    ax.add_patch(FancyArrowPatch((16.75, ty), (17.9, ty), arrowstyle="-|>", mutation_scale=30, color=INK, lw=4))
    ax.text(17.95, ty - 0.7, "Output", fontsize=32, fontweight="bold", color=INK, ha="right", va="center")
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(os.path.join(OUT, "unet_simple.png"), facecolor="white")
    plt.close(fig)


def write_selection(info):
    ours_pi = per_image(f"{OURS}_s0", "test")
    med = float(np.median(list(ours_pi.values())))
    lines = ["# Example selection for the story deck", "",
             "Ours = A2 at 50k iterations (results/final_selection.json), seed 0 outputs. Real frames: mask-robust Ours + SILT mask.", "",
             "## phantom_before_after.png", "",
             "Rule: hard-shadow test set (darker shadows); YOLOP (conf 0.25) reports at least one phantom box on the shadowed input "
             "and none on Ours (phantom = detection with IoU < 0.3 to every ground-truth vehicle and > 50% of its box in shadow).",
             "Images satisfying the rule: baeb1657-6169cccd, b28cb5d3-c4758dfd, b3064012-5a01e51a. Picked "
             f"**{PHANTOM[0]}** (the phantom sits clearly inside a long pole shadow; in the other two it is a small box among parked cars).", "",
             "## grid_synthetic.png", "",
             f"Rule (original test set, exact mask): shadow > 4% of the image; the largest connected region covers > 70% of the mask; "
             f"Ours inside-shadow PSNR above the test median ({med:.2f} dB). Then 1 vehicle, 1 pole/overpass and 2 tree shadows, picked by eye among the images that pass.", "",
             "| Row | Stem | Type | Ours PSNR_in (dB) |", "|---|---|---|---|"]
    for i, (s, t) in enumerate(GRID_SYN):
        lines.append(f"| {i + 1} | {s} | {t} | {ours_pi[s]:.2f} |")
    lines += ["", "Only one vehicle shadow passes the rule (c767ad39-1c9a5ce2).", "",
              "## grid_real.png", "",
              "CULane shadow test frames (300-frame list) where the SILT shadow map visually follows the road shadows, picked by eye from "
              "the frames ranked by SILT mask area. These frames are illustrations, not a performance claim (on the 300-frame list Ours-real lowers lane F1).", ""]
    lines += [f"- {n}" for n in GRID_REAL]
    lines += ["", "## roads_1..4.jpg", "", "CULane shadow-split frames with large, obvious shadows (tree avenue, overpass, wall/building, van + trees), full resolution, unmodified:", ""]
    lines += [f"- roads_{i + 1}.jpg: {n}" for i, n in enumerate(ROADS)]
    if info.get("why"):
        w = info["why"]
        lines += ["", "## why_fourier.png", "",
                  f"Image {w['stem']}; rule: over the 4 grid_synthetic images, the 32x32 window (stride 8) fully inside the shadow core (mask >= 0.95) with the largest "
                  f"pixel standard deviation in the clean image. Window top-left (y, x) = {w['window']}. Grayscale, log(1+|F|), shared colour scale.",
                  f"Mean |phase difference| to clean: shadowed {w['mean_abs_phase_diff']['Shadowed']:.3f} rad, ours {w['mean_abs_phase_diff']['Ours']:.3f} rad; "
                  f"mean |log-amplitude difference| to clean: shadowed {w['mean_abs_logamp_diff']['Shadowed']:.3f}, ours {w['mean_abs_logamp_diff']['Ours']:.3f}."]
    open(os.path.join(OUT, "selection.md"), "w").write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    only = set(a.only.split(",")) - {""}
    info = {}
    todo = ["phantom", "grid_synthetic", "grid_real", "roads", "oracle", "journey", "sota", "why_fourier", "unet_simple"]
    for name in todo:
        if only and name not in only:
            continue
        r = globals()[name]()
        if name == "why_fourier":
            info["why"] = r
        print(name, "done", r if r is not None else "")
    if not only:
        write_selection(info)


if __name__ == "__main__":
    main()
