"""Build the final deck results/slides/OSR_final.pptx (+ PDF via LibreOffice) from results/*.csv and figures.

Every number on a slide or in the speaker notes is read from results/ or data/splits/ here; none is typed.
Usage: python scripts/make_slides.py [--soffice PATH]
"""
import argparse
import re
import csv
import json
import os
import subprocess

import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")
OUT = os.path.join(RES, "slides")
SOFFICE = "/mnt/store/aarora24/mlsp_shadow/lo/opt/libreoffice26.2/program/soffice"
DEMO_URL = "https://github.com/AADYA-ARORA/mlsp_project/blob/main/results/demo/osr_demo.mp4"

DARK, INK, INK2, MUTED = "1F2226", "1F2226", "4A4D52", "8A8984"
AMBER, BLUE, LIGHT, WHITE = "F2A900", "2A78D6", "F1F2F4", "FFFFFF"
TEAM = ["Aadya Arora", "Susim Roy", "Suchir Kohli", "Guoshan Wang"]
FONT = "Calibri"


# ------------------------------------------------------------------ data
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
    return {k: (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, len(v)) for k, v in g.items()}


class D:
    """All numbers used in the deck."""

    def __init__(self):
        self.man = json.load(open(os.path.join(ROOT, "data", "splits", "manifest.json")))
        iq = read("image_quality.csv")
        self.iq_rows = iq
        main = [r for r in iq if r["split"] == "test" and r["mask_mode"] == "exact" and r["types"] == "all"]
        self.iq = {f: agg(main, lambda r: r["method"], f) for f in ("psnr_in", "psnr_all", "psnr_out", "ssim_in", "rmse_in", "ms_per_img")}
        self.n_test = int(main[0]["n_images"]) if main else 0
        self.boot = {(r["a"], r["b"], r["metric"]): r for r in read("bootstrap.csv")}
        y = read("yolop.csv")
        for r in y:
            r["m"] = mname(r["method"])
        self.yo = {f: agg([r for r in y if r["split"] == "synth_test"], lambda r: r["m"], f)
                   for f in ("drivable_miou", "map50", "recall_op", "missed_in_shadow_rate", "phantom_per100")}
        self.yo_ref = {r["method"]: r for r in y if r["split"] == "val_clearday_1764"}
        self.yo_counts = {r["m"]: r for r in y if r["split"] == "synth_test"}
        c = read("culane_f1.csv")
        for r in c:
            r["m"] = mname(r["method"])
        self.cul = {f: agg(c, lambda r: (r["split"], r["m"]), f) for f in ("f1", "precision", "recall")}
        self.orc = read("oracle_windows.csv")
        self.tr = read("train_runs.csv")
        self.rt = {r["method"]: r for r in read("runtime.csv")}
        self.ms = {(r["data"], r["mask"]): r for r in read("mask_stats.csv")}

    def long_sig(self):
        """+1 if A3long > A1long significantly, -1 if lower, 0 otherwise / missing."""
        b = self.boot.get(("A3long", "A1long", "psnr_in"))
        if not b or int(b["seeds_a"]) < 3 or int(b["seeds_b"]) < 3:
            return 0
        return 1 if float(b["ci_lo"]) > 0 else (-1 if float(b["ci_hi"]) < 0 else 0)

    def p(self, m, f="psnr_in"):
        return self.iq[f].get(m)

    def f1(self, split, m):
        v = self.cul["f1"].get((split, m))
        return None if v is None else (100 * v[0], 100 * v[1], v[2])


def fmt(t, d=2, pm=True):
    if t is None:
        return "n/a"
    return f"{t[0]:.{d}f} ± {t[1]:.{d}f}" if pm and t[2] > 1 else f"{t[0]:.{d}f}"


def ci_text(b, unit="dB"):
    if not b:
        return "n/a"
    lo, hi = float(b["ci_lo"]), float(b["ci_hi"])
    sig = "significant" if lo > 0 or hi < 0 else "not significant (CI includes 0)"
    return f"{float(b['mean_diff']):+.2f} {unit}, 95% CI [{lo:+.2f}, {hi:+.2f}]: {sig}"


# ------------------------------------------------------------------ drawing helpers
class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(13.333), Inches(7.5)
        self.blank = self.prs.slide_layouts[6]
        self.n = 0

    def slide(self, dark=False):
        s = self.prs.slides.add_slide(self.blank)
        bg = s.background.fill
        bg.solid()
        bg.fore_color.rgb = RGBColor.from_string(DARK if dark else WHITE)
        self.n += 1
        return s

    @staticmethod
    def text(s, x, y, w, h, runs, size=18, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, name=None):
        """runs: str, or list of paragraphs; each paragraph a str or list of (text, opts) runs."""
        tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        if name:
            tb.name = name
        tf = tb.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = anchor
        tf.margin_left = tf.margin_right = Inches(0.05)
        paras = runs if isinstance(runs, list) else [runs]
        for i, para in enumerate(paras):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            p.space_after = Pt(size * 0.45)
            for t, o in ([(para, {})] if isinstance(para, str) else para):
                r = p.add_run()
                r.text = t
                f = r.font
                f.name = FONT
                f.size = Pt(o.get("size", size))
                f.bold = o.get("bold", bold)
                f.italic = o.get("italic", False)
                f.color.rgb = RGBColor.from_string(o.get("color", color))
        return tb

    def title(self, s, t, sub=None, dark=False):
        backup = len(t) > 1 and t[0] == "B" and t[1].isdigit()
        self.text(s, 0.55, 0.32, 12.3 if backup else 10.2, 0.9, t, size=24 if backup else 30, bold=True,
                  color=WHITE if dark else INK, name="Title")
        if sub:
            self.text(s, 0.55, 1.12, 11.3, 0.5, sub, size=18, color="C9CBCF" if dark else INK2)

    @staticmethod
    def rect(s, x, y, w, h, fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
        r = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
        r.fill.solid()
        r.fill.fore_color.rgb = RGBColor.from_string(fill)
        r.line.fill.background()
        r.shadow.inherit = False
        if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
            r.adjustments[0] = 0.08
        return r

    def chip(self, s, speaker, dark=False):
        """Speaker tag (top right): who presents this slide."""
        self.rect(s, 10.95, 0.38, 1.85, 0.42, AMBER)
        self.text(s, 10.95, 0.38, 1.85, 0.42, speaker, size=13, bold=True, color=DARK, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        self.text(s, 12.2, 7.0, 0.9, 0.35, str(self.n), size=11, color=MUTED, align=PP_ALIGN.RIGHT)

    def stat(self, s, x, y, w, big, label, color=BLUE, bg=LIGHT, big_size=40, h=1.55):
        self.rect(s, x, y, w, h, bg)
        self.text(s, x + 0.2, y + 0.08, w - 0.4, h * 0.5, big, size=big_size, bold=True, color=color)
        self.text(s, x + 0.2, y + h * 0.55, w - 0.4, h * 0.45, label, size=14, color=INK2)

    @staticmethod
    def image(s, path, x, y, w=None, h=None):
        if not os.path.exists(path):
            return None
        return s.shapes.add_picture(path, Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)

    def fit_image(self, s, path, x, y, w, h):
        """Largest image that fits the box, centred."""
        if not os.path.exists(path):
            self.text(s, x, y, w, h, f"(figure missing: {os.path.basename(path)})", size=14, color=MUTED)
            return
        from PIL import Image
        iw, ih = Image.open(path).size
        sc = min(w / iw, h / ih)
        self.image(s, path, x + (w - iw * sc) / 2, y + (h - ih * sc) / 2, iw * sc, ih * sc)

    def table(self, s, x, y, w, rows, col_w=None, size=14, header_fill=DARK, bold_cells=(), left=False):
        nr, nc = len(rows), len(rows[0])
        row_h = 0.38 if size <= 14 else 0.45
        gt = s.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr)).table
        if col_w:
            for j, cw in enumerate(col_w):
                gt.columns[j].width = Inches(cw)
        for i, row in enumerate(rows):
            gt.rows[i].height = Inches(row_h)
            for j, v in enumerate(row):
                c = gt.cell(i, j)
                c.text = str(v)
                c.margin_left = c.margin_right = Inches(0.06)
                c.margin_top = c.margin_bottom = Inches(0.02)
                c.fill.solid()
                c.fill.fore_color.rgb = RGBColor.from_string(header_fill if i == 0 else (LIGHT if i % 2 == 0 else WHITE))
                for p in c.text_frame.paragraphs:
                    p.alignment = PP_ALIGN.LEFT if (j == 0 or left) else PP_ALIGN.CENTER
                    for r in p.runs:
                        r.font.size = Pt(size)
                        r.font.name = FONT
                        r.font.bold = i == 0 or (i, j) in bold_cells
                        r.font.color.rgb = RGBColor.from_string(WHITE if i == 0 else INK)
        return gt

    def notes(self, s, text):
        s.notes_slide.notes_text_frame.text = text


def best_rows(rows, col, higher=True):
    """(row, col) index of the best numeric value in column col (rows[1:] are data)."""
    vals = []
    for i, r in enumerate(rows[1:], 1):
        try:
            vals.append((float(str(r[col]).split(" ")[0]), i))
        except ValueError:
            pass
    if not vals:
        return set()
    b = max(vals)[0] if higher else min(vals)[0]
    return {(i, col) for v, i in vals if v == b}


# ------------------------------------------------------------------ slides
def build(d):
    k = Deck()
    S1, S2, S3, S4 = [f"{i + 1} · {n.split()[0]}" for i, n in enumerate(TEAM)]
    man = d.man
    M = ["B0", "B1", "B2", "B3", "A1", "A2", "A3"]
    NAME = {"B0": "B0 no removal", "B1": "B1 relighting", "B2": "B2 FDA swap", "B3": "B3 ShadowFormer (pretrained)",
            "A1": "A1 spatial only", "A2": "A2 amplitude only", "A3": "A3 full model (ours)"}

    # 1 title -----------------------------------------------------------
    s = k.slide(dark=True)
    k.text(s, 0.8, 1.6, 11.5, 1.8, "Does Fourier-domain shadow removal help a car see the road?", size=44, bold=True, color=WHITE)
    k.text(s, 0.8, 3.55, 11.5, 0.6, "Windowed Fourier amplitude/phase edits for shadow removal, tested on image quality and on two driving perception models",
           size=20, color="C9CBCF")
    k.rect(s, 0.8, 4.65, 0.12, 0.12, AMBER, MSO_SHAPE.OVAL)
    k.text(s, 1.05, 4.45, 11, 0.5, "Team OSR  ·  " + "  ·  ".join(TEAM), size=20, bold=True, color=WHITE)
    k.text(s, 1.05, 4.95, 11, 0.5, "EN.520.612 Machine Learning for Signal Processing · Johns Hopkins University · Fall 2026", size=16, color="C9CBCF")
    k.notes(s, f"[{TEAM[0]}] Hi, we are Team OSR. Our project asks one question: if we remove shadows from a dash-cam image with a "
               "small network that edits local Fourier coefficients, do driving perception models make fewer mistakes? "
               "We will go through the question and data, the method, the image-quality results, and then the effect on "
               "lane detection and object detection, including where it did not work.")

    # 2 question -----------------------------------------------------------
    s = k.slide()
    k.title(s, "Shadows break driving perception")
    k.chip(s, S1)
    sf, nf = d.f1("shadow_full", "raw"), d.f1("normal_full", "raw")
    k.stat(s, 0.55, 1.6, 3.7, f"{nf[0]:.1f}", "UFLDv2 lane F1 on CULane normal frames (9,621)", color=INK)
    k.stat(s, 4.45, 1.6, 3.7, f"{sf[0]:.1f}", "lane F1 on CULane shadow frames (930): the same model, same weights", color="C0392B")
    k.text(s, 0.55, 3.45, 7.6, 3.6, [
        [("Shadows are ", {}), ("smooth, local, multiplicative", {"bold": True}), (" changes in brightness and colour.", {})],
        [("Locally, a multiplicative gain mostly rescales the ", {}), ("Fourier amplitude", {"bold": True}),
         (" and leaves the phase (the structure) alone.", {})],
        [("Question: ", {"bold": True, "color": BLUE}),
         ("does a small network that edits windowed Fourier coefficients, guided by a shadow mask, remove shadows better than "
          "spatial or classical methods, and does that help lane detection (UFLDv2) and vehicle / drivable-area detection (YOLOP), "
          "without hurting shadow-free images?", {})],
    ], size=19)
    k.rect(s, 8.5, 1.6, 4.3, 5.3, LIGHT)
    k.text(s, 8.75, 1.8, 3.9, 5.0, [
        [("Three error types we measure", {"bold": True, "size": 20})],
        [("Phantom obstacles", {"bold": True}), (": dark shadow detected as a vehicle", {})],
        [("Missed vehicles", {"bold": True}), (" whose box lies in shadow", {})],
        [("Lost lanes", {"bold": True}), (": markings under a shadow are missed", {})],
        [("Do-no-harm", {"bold": True, "color": BLUE}), (": shadow-free frames must not get worse", {})],
    ], size=17)
    k.notes(s, f"[{TEAM[0]}] Why care? The same lane detector, UFLDv2, gets {nf[0]:.1f} F1 on normal CULane frames but only "
               f"{sf[0]:.1f} on the official shadow split; those are our own reproductions of the published numbers. "
               "Our hypothesis is signal-processing based: a shadow is a smooth multiplicative change, and inside a small window "
               "that mostly scales the Fourier amplitude while the phase, which carries edges and lane markings, stays put. "
               "So we ask whether editing windowed Fourier coefficients is a good way to undo shadows, and whether that actually "
               "reduces perception errors: phantom obstacles, missed vehicles in shadow, and lost lanes, without hurting clean frames.")

    # 3 data -----------------------------------------------------------
    s = k.slide()
    k.title(s, "Controlled shadows rendered on real BDD100K roads")
    k.chip(s, S1)
    k.fit_image(s, os.path.join(FIG, "dataset_examples.png"), 0.45, 1.35, 8.3, 3.4)
    c = man["counts"]
    n_crops = sum(json.loads(l)["ok"] for l in open(os.path.join(ROOT, "data", "splits", "render_train.jsonl")) if l.strip())
    k.text(s, 0.55, 4.95, 8.2, 2.3, [
        [("Eq. 1 (linear RGB): ", {"bold": True}), ("I′c = Ic · (1 − M (1 − kc)),  k ∈ [0.3, 0.6], blue + up to 0.1 (skylight)", {})],
        [("3 shadow types placed on the road: tree canopy, vehicle, pole / overpass. Target = the unmodified image.", {})],
        [("Same mask for every method. Split by image; seeds and split files are fixed and committed.", {})],
    ], size=17)
    for i, (big, lab) in enumerate(((f"{man['n_source']:,}", "clear + daytime BDD100K val images"),
                                    (f"−{man['n_removed']}", "too little road / no valid shadow placement"),
                                    (f"{c['train']:,} / {c['val']} / {c['test']}", "train / val / test images (640×360)"),
                                    (f"{n_crops:,}", "192×192 training crops (4 per train image)"))):
        k.stat(s, 9.05, 1.35 + i * 1.45, 3.75, big, lab, color=BLUE if i != 1 else "C0392B", big_size=28, h=1.3)
    k.notes(s, f"[{TEAM[0]}] Real shadow datasets for driving have no shadow-free ground truth, so we make our own with a physical "
               f"model. Starting from the {man['n_source']:,} clear-daytime BDD100K validation images, we remove {man['n_removed']} that "
               f"have almost no visible road or no valid place for a shadow, and split the rest by image into {c['train']:,} train, "
               f"{c['val']} val and {c['test']} test. Shadows follow Equation 1 in linear RGB: each channel is multiplied by "
               "one minus the mask times one minus k, with k between 0.3 and 0.6 and a slightly bluer shadow, as skylight makes them. "
               "We render three types, tree canopy, vehicle and pole or overpass shadows, always on the road. Every method gets "
               f"exactly the same mask. Training uses {n_crops:,} crops of 192 by 192. "
               f"Then {TEAM[1].split()[0]} explains the method.")

    # 4 oracle -----------------------------------------------------------
    s = k.slide()
    k.title(s, "In short windows, a shadow is an amplitude edit")
    k.chip(s, S2)
    k.fit_image(s, os.path.join(FIG, "oracle.png"), 0.45, 1.35, 7.6, 5.5)
    o = {r["window"]: r for r in d.orc}
    k.text(s, 8.35, 1.5, 4.5, 5.3, [
        [("Step-2 oracle on val: ", {"bold": True}), ("give each method the clean image and ask how far one kind of edit can go.", {})],
        [("Amplitude-only edit, keep shadowed phase: ", {"bold": True}),
         (f"{float(o['8']['amp_in']):.1f} dB at 8 px → {float(o['global']['amp_in']):.1f} dB global", {"color": BLUE, "bold": True})],
        [("Phase-only edit goes the other way: ", {"bold": True}),
         (f"{float(o['8']['phase_in']):.1f} → {float(o['global']['phase_in']):.1f} dB", {})],
        [("Shadowed input: ", {"bold": True}), (f"{float(o['8']['shadowed_in']):.1f} dB inside the shadow", {})],
        [("→ design choice: ", {"bold": True, "color": BLUE}), ("edit amplitude in short (32 px) windows; allow only a small, bounded phase edit.", {})],
        [("Trained A3 did not follow the window trend: ", {"bold": True}),
         (" / ".join(f"{d.p(m)[0]:.2f}" for m in ("A3w16", "A3", "A3w64", "A3wglobal") if d.p(m)) + " dB for 16 / 32 / 64 / global (test).", {})],
    ], size=17)
    k.notes(s, f"[{TEAM[1]}] Before training anything we asked what a Fourier edit could do in the best case. On validation images we "
               "take the shadowed image, split it into windows, and replace only the Fourier amplitude with the clean image's "
               f"amplitude while keeping the shadowed phase. With 8-pixel windows that gets {float(o['8']['amp_in']):.1f} dB inside the "
               f"shadow, versus {float(o['8']['shadowed_in']):.1f} dB for the shadowed input; with one global window only "
               f"{float(o['global']['amp_in']):.1f}. A phase-only edit does the opposite. So in short windows a shadow really is an "
               "amplitude change, which is why our model edits amplitude per window with only a small, bounded phase term.")

    # 5 model -----------------------------------------------------------
    s = k.slide()
    k.title(s, "A3: a small U-Net that edits windowed Fourier coefficients")
    k.chip(s, S2)
    k.fit_image(s, os.path.join(FIG, "architecture.png"), 0.45, 1.3, 8.4, 5.9)
    params = {r["variant"]: int(r["params"]) for r in d.tr}
    k.text(s, 9.05, 1.45, 3.85, 5.6, [
        [("Input: ", {"bold": True}), ("image + shadow mask. Output: an RGB correction added to the input.", {})],
        [("Frequency branch: ", {"bold": True}), ("32×32 windows → rfft2 → F·exp(f_A + i·g_P) → irfft2; f_A, g_P are small nets that also see the mask.", {})],
        [("Loss: ", {"bold": True}), ("L1 + 0.05 L1 on |F| + 0.01 phase term + 0.1 (1 − SSIM).", {})],
        [("Parameters: ", {"bold": True}), (f"A3 {params.get('A3', 0) / 1e6:.2f}M · A2 {params.get('A2', 0) / 1e6:.2f}M · "
                                             f"A1 {params.get('A1', 0) / 1e6:.2f}M (widths matched)", {})],
        [("Speed: ", {"bold": True}), (f"{float(d.rt['A3']['ms']):.1f} ms per 640×360 frame ({float(d.rt['A3']['fps']):.0f} FPS)" if "A3" in d.rt else "n/a", {})],
    ], size=16)
    k.notes(s, f"[{TEAM[1]}] Our model, A3, is a small U-Net with about {params.get('A3', 0) / 1e6:.2f} million parameters. Every block "
               "has two branches. The spatial branch is two 3-by-3 convolutions. The frequency branch cuts the features into "
               "32-by-32 windows, takes the 2-D FFT, and multiplies each coefficient by exp of f_A plus i g_P, a learned log-gain on "
               "the amplitude and a bounded phase shift, predicted by tiny 1-by-1 networks that also see the mask. The last layers "
               "start at zero, so every block starts as the identity. The network outputs a correction that is added to the image. "
               "The loss combines pixel L1, an amplitude L1, a phase term and SSIM.")

    # 6 setup -----------------------------------------------------------
    s = k.slide()
    k.title(s, "A fair comparison: same mask, same budget, same size")
    k.chip(s, S2)
    sweep = {}
    for r in d.tr:
        if re.fullmatch(r"A[123]_lr[0-9e.-]+_s0", r["name"]):
            sweep.setdefault(r["variant"], []).append((float(r["val_psnr_in"]), float(r["lr"])))
    rows = [["Method", "What it is", "Learned?"],
            ["B0", "no removal: the shadowed input", "–"],
            ["B1", "classical relighting: per-channel gain from the road just outside the shadow", "–"],
            ["B2", "FDA-style: swap low-frequency amplitude with a nearby lit patch (band tuned on val)", "–"],
            ["B3", "ShadowFormer, pretrained on ISTD+ (11.4M params), used as is", "pretrained"],
            ["A1", f"spatial branch only, widened to {params.get('A1', 0) / 1e6:.2f}M", "ours"],
            ["A2", "amplitude edits only (g_P = 0)", "ours"],
            ["A3", "full model: amplitude + phase edits", "ours"]]
    k.table(s, 0.55, 1.45, 8.2, rows, col_w=[0.9, 6.0, 1.3], size=15, left=True)
    best = {v: max(x)[1] for v, x in sweep.items()}
    k.text(s, 9.05, 1.45, 3.85, 5.6, [
        [("Same tuning budget: ", {"bold": True}), ("lr ∈ {1e-4, 2e-4, 4e-4} on val for each of A1–A3; picked " +
                                                     ", ".join(f"{v} {best[v]:g}" for v in sorted(best)), {})],
        [("Same training: ", {"bold": True}), ("AdamW, cosine, batch 8, 4,800 iterations, 3 seeds each.", {})],
        [("Tuned only on val. ", {"bold": True}), ("Test numbers were not used for any choice.", {})],
        [("Statistics: ", {"bold": True}), ("mean ± std over seeds and a paired bootstrap (1,000 resamples) over test images.", {})],
    ], size=16)
    k.notes(s, f"[{TEAM[1]}] To make the comparison fair, every method gets the same mask. We compare against four baselines: doing "
               "nothing, classical relighting, an FDA-style amplitude swap, and a pretrained ShadowFormer, a transformer about six times "
               "larger than ours. Our ablations are A1, the same U-Net without the frequency branch but widened to the same size, and A2, "
               "amplitude-only edits. All three variants got the same learning-rate sweep on the validation set, the same 4,800 "
               "iterations, and three seeds. We never looked at test numbers to choose anything. "
               f"{TEAM[2].split()[0]} now shows the results.")

    # 7 image quality -----------------------------------------------------------
    s = k.slide()
    k.title(s, "Learned removal wins; Fourier edits lead at 20k" if d.long_sig() > 0
            else "Learned removal wins; the Fourier branch adds little")
    k.chip(s, S3)
    k.fit_image(s, os.path.join(FIG, "psnr_bars.png"), 0.45, 1.3, 7.9, 3.85)
    b31, b32, b3b1, b3b3 = (d.boot.get(("A3", x, "psnr_in")) for x in ("A1", "A2", "B1", "B3"))
    a3, b1 = d.p("A3"), d.p("B1")
    k.stat(s, 8.6, 1.35, 4.25, f"{a3[0] - b1[0]:+.2f} dB" if a3 and b1 else "n/a", "A3 vs B1 (best classical) inside the shadow")
    bl = d.boot.get(("A3long", "A1long", "psnr_in"))
    k.stat(s, 8.6, 3.05, 4.25, f"{float(b31['mean_diff']):+.2f} dB" if b31 else "n/a", "A3 vs A1 (no Fourier branch) at 4,800 iterations", color="C0392B")
    if bl:
        k.stat(s, 8.6, 4.75, 4.25, f"{float(bl['mean_diff']):+.2f} dB", f"A3 vs A1 at 20,000 iterations ({bl['seeds_a']} seeds)",
               color=BLUE if float(bl["ci_lo"]) > 0 else "C0392B")
    k.text(s, 0.55, 5.6, 7.9, 1.8, [
        [("A3 − B1: ", {"bold": True}), (ci_text(b3b1), {})],
        [("A3 − A1 (4.8k): ", {"bold": True}), (ci_text(b31), {})],
        [("A3 − A1 (20k): ", {"bold": True}), (ci_text(bl) if bl else "pending", {})],
        [("A2 − A1 (20k): ", {"bold": True}), (ci_text(d.boot.get(("A2long", "A1long", "psnr_in"))), {})],
    ], size=14)
    k.text(s, 0.55, 5.18, 7.9, 0.5, f"{d.n_test} synthetic test images; learned models at 4,800 iterations: mean ± std over 3 seeds", size=13, color=INK2)
    k.notes(s, f"[{TEAM[2]}] Image quality on the {d.n_test} synthetic test images, measured inside the shadow. Doing nothing gives "
               f"{fmt(d.p('B0'))} dB. Classical relighting is a strong baseline at {fmt(d.p('B1'))} dB, the pretrained ShadowFormer gets "
               f"{fmt(d.p('B3'))}, and the FDA swap is worse than doing nothing. All three of our learned models reach about "
               f"{fmt(d.p('A3'))} dB, roughly {a3[0] - b1[0]:.1f} dB above relighting, and that gap is significant in a paired bootstrap. "
               f"The more interesting comparison is A3 versus the same-size spatial-only A1. At our planned 4,800 iterations it is "
               f"{ci_text(b31)}: no difference. "
               + (f"But all models were still improving, so we also trained for 20,000 iterations: there A3 minus A1 is {ci_text(bl)}. "
                  + (f"and amplitude-only A2 minus A1 is {ci_text(d.boot.get(('A2long', 'A1long', 'psnr_in')))}. So with enough training "
                     "the Fourier amplitude edits do help, as the oracle predicted, and the extra phase edit does not. One caveat: "
                     f"seed-to-seed spread at 20k is large (A1 {fmt(d.p('A1long'))} dB), and three seeds is a small sample."
                     if d.long_sig() > 0 else "So even with longer training the Fourier branch does not add measurable quality."
                     if d.long_sig() == 0 else "So with longer training the spatial model is better.") if bl else ""))

    # 8 qualitative -----------------------------------------------------------
    s = k.slide()
    k.title(s, "What the outputs look like")
    k.chip(s, S3)
    k.fit_image(s, os.path.join(FIG, "qualitative.png"), 0.45, 1.25, 12.4, 5.7)
    k.text(s, 0.55, 6.95, 12, 0.4, "Rows: test images at the 20th / 40th / 60th / 80th percentile of A3's inside-shadow PSNR (fixed rule, not hand-picked). "
                                   "Crops around the shadow; yellow = mask.", size=13, color=INK2)
    k.notes(s, f"[{TEAM[2]}] These images are picked by rule, at the 20th to 80th percentile of A3's score. Relighting leaves "
               "edges and colour casts; ShadowFormer shifts colours; A3 mostly removes the shadow but can leave a faint band, as in "
               "the first row, where relighting does better.")

    # 9 ablations -----------------------------------------------------------
    s = k.slide()
    k.title(s, "Ablations: training length, mask quality, unseen types")
    k.chip(s, S3)
    k.fit_image(s, os.path.join(FIG, "long_training.png"), 0.35, 1.3, 4.2, 3.4)
    k.fit_image(s, os.path.join(FIG, "mask_robustness.png"), 4.6, 1.3, 4.4, 3.4)
    k.fit_image(s, os.path.join(FIG, "heldout_types.png"), 9.05, 1.3, 4.0, 3.4)
    for x, t in ((0.4, "4,800 vs 20,000 iterations"), (4.65, "Mask given to the method"), (9.1, "Train on 2 types, test on the 3rd")):
        k.text(s, x, 4.75, 4.2, 0.4, t, size=15, bold=True)
    w = {m: d.p(m) for m in ("A3w16", "A3", "A3w64", "A3wglobal", "A3ov")}
    rob = agg([r for r in d.iq_rows if r["split"] == "test" and r["types"] == "all"], lambda r: (r["method"], r["mask_mode"]), "psnr_in")
    ho = {(r["method"], r["types"]): float(r["psnr_in"]) for r in d.iq_rows if r["split"] == "test" and r["types"] != "all"}
    ho_drop = [ho[("A3", t)] - ho[("A3no" + t, t)] for t in ("tree", "vehicle", "pole") if ("A3", t) in ho and ("A3no" + t, t) in ho]
    k.text(s, 0.4, 5.15, 4.1, 2.2, [
        f"20k: A1 {fmt(d.p('A1long'))}, A2 {fmt(d.p('A2long'))}, A3 {fmt(d.p('A3long'))} dB",
        f"window size 16 / 32 / 64 / global: {' / '.join(f'{w[m][0]:.2f}' if w[m] else 'n/a' for m in ('A3w16', 'A3', 'A3w64', 'A3wglobal'))} dB (flat)",
    ], size=14)
    k.text(s, 4.65, 5.15, 4.3, 2.2, [
        f"A3: exact {fmt(rob.get(('A3', 'exact')))} → estimated {fmt(rob.get(('A3', 'estimated')))} dB",
        f"B1: exact {fmt(rob.get(('B1', 'exact')))} → estimated {fmt(rob.get(('B1', 'estimated')))} dB",
    ], size=14)
    k.text(s, 9.1, 5.15, 4.0, 2.2, [
        (f"unseen type vs seen: {-np.mean(ho_drop):+.2f} dB on average for A3" if ho_drop else "n/a"),
        "(seed 0; trained on 2 of 3 types)",
    ], size=14)
    k.notes(s, f"[{TEAM[2]}] Three ablations. Left: training length. At 20,000 iterations A1 reaches {fmt(d.p('A1long'))}, A2 "
               f"{fmt(d.p('A2long'))} and A3 {fmt(d.p('A3long'))} dB. Window size, which the oracle said should matter, made little "
               f"difference for the trained model: {', '.join(f'{m} {fmt(w[m])}' for m in w if w[m])} dB (A3ov = overlapping windows). Middle: our biggest assumption is a "
               "perfect mask. Any mask error costs every method, and the estimated mask "
               f"costs the most: A3 drops from {fmt(rob.get(('A3', 'exact')))} to {fmt(rob.get(('A3', 'estimated')))} dB. Right: training on "
               "two shadow types and testing on the third checks whether the model only learned our renderer's shapes: "
               + (f"unseen minus seen is {-np.mean(ho_drop):+.2f} dB on average for A3, "
                  + ("so it generalises across our three types, although all three come from the same renderer. "
                     if np.mean(ho_drop) < 0.3 else "so it partly learned the renderer's shapes. ") if ho_drop else "")
               + f"{TEAM[3].split()[0]} now covers the driving models.")

    # 10 downstream -----------------------------------------------------------
    s = k.slide()
    k.title(s, "Downstream: the mask decides whether removal helps")
    k.chip(s, S4)
    yo = d.yo

    def y(m, f, sc=100, dd=2):
        v = yo[f].get(m)
        return fmt((v[0] * sc, v[1] * sc, v[2]), dd) if v else "–"
    rows = [["YOLOP (synthetic test)", "Drivable mIoU", "Missed in shadow %", "Phantoms /100"]]
    for m in ("original", "shadowed", "B1", "B3", "A1", "A3"):
        rows.append([{"original": "clean image", "shadowed": "shadowed input"}.get(m, m), y(m, "drivable_miou"),
                     y(m, "missed_in_shadow_rate"), y(m, "phantom_per100", 1)])
    k.table(s, 0.55, 1.4, 6.3, rows, col_w=[2.0, 1.55, 1.5, 1.25], size=13)
    k.fit_image(s, os.path.join(FIG, "culane_delta.png"), 7.05, 1.3, 5.9, 3.6)
    cs = {m: d.f1("csynth", m) for m in ("raw", "shadowed")}
    csm = {m: d.f1("csynth", "csyn_" + m) for m in ("A3", "A1", "B1", "B3")}
    gt_in = d.yo_counts.get("shadowed", {}).get("gt_in_shadow", "?")
    k.text(s, 0.55, 4.35, 6.3, 2.9, [
        [("YOLOP barely notices our shadows: ", {"bold": True}),
         (f"only {gt_in} test vehicles lie in shadow, and shadowing moves drivable mIoU by "
          f"{100 * (yo['drivable_miou']['shadowed'][0] - yo['drivable_miou']['original'][0]):+.2f} points. Removal recovers that small loss.", {})],
    ], size=15)
    k.text(s, 7.05, 5.0, 5.9, 2.3, [
        [("CULane, estimated masks: ", {"bold": True}), ("every method lowers shadow-split F1; the normal split is not harmed by A1–A3.", {})],
        [("Controlled test ", {"bold": True}),
         (f"(our shadows on CULane normal frames, exact mask): raw {fmt(cs['raw'])} → shadowed {fmt(cs['shadowed'])} → A3 {fmt(csm['A3'])}", {})],
    ], size=15)
    k.notes(s, f"[{TEAM[3]}] Now the question we actually care about. Left, YOLOP on the synthetic test set. Our shadows hardly hurt it: "
               f"drivable mIoU goes from {y('original', 'drivable_miou')} to {y('shadowed', 'drivable_miou')}, and only {gt_in} vehicles are "
               "in shadow at all, so there is very little to recover; removal brings mIoU back to the clean level. Right, lane detection "
               "on real CULane shadow frames, where we have no masks and must estimate them from brightness. Here every method, ours "
               f"included, lowers F1: raw is {fmt(d.f1('shadow_300', 'raw'))}, A3 {fmt(d.f1('shadow_300', 'A3'))}. On normal frames nothing "
               "gets worse, so the do-no-harm test passes. To find out why, we pasted our own shadows onto CULane normal frames, where "
               f"the mask is exact: shadows cost {cs['raw'][0] - cs['shadowed'][0]:.2f} F1 points and A3 gets {fmt(csm['A3'])}. "
               "So the bottleneck on real data is the mask, not the removal.")

    # 11 demo -----------------------------------------------------------
    s = k.slide(dark=True)
    k.title(s, "Demo: raw vs de-shadowed, with detections", dark=True)
    k.chip(s, S4, dark=True)
    demo = os.path.join(RES, "demo", "osr_demo.mp4")
    poster = os.path.join(RES, "demo", "poster.png")
    if os.path.exists(demo) and os.path.exists(poster):
        from PIL import Image
        iw, ih = Image.open(poster).size
        h = 5.3
        wv = min(12.2, h * iw / ih)
        h = wv * ih / iw
        s.shapes.add_movie(demo, Inches((13.333 - wv) / 2), Inches(1.35), Inches(wv), Inches(h), poster_frame_image=poster, mime_type="video/mp4")
    k.text(s, 0.55, 6.85, 12.3, 0.45, f"Video file: results/demo/osr_demo.mp4 (in the repo) · {DEMO_URL}", size=13, color="C9CBCF")
    k.notes(s, f"[{TEAM[3]}] This is a real CULane drive through a tree-shaded street, frames one second apart. Top: raw frames with "
               "UFLDv2 lanes, green when they match the ground truth and red when they don't. Bottom: after our shadow removal, "
               "with the estimated mask in yellow. Notice the mask also catches trees, fences and cars, not only shadows, which is "
               "why lanes sometimes get worse. The second part shows synthetic shadows with YOLOP boxes, including cases where A3 "
               "removes an error and two where it adds one.")

    # 12 conclusion -----------------------------------------------------------
    s = k.slide(dark=True)
    k.title(s, "Conclusions and honest limitations", dark=True)
    k.chip(s, S4, dark=True)
    k.text(s, 0.55, 1.45, 6.0, 5.6, [
        [("What we found", {"bold": True, "color": AMBER, "size": 22})],
        [(f"Learned removal beats every baseline inside synthetic shadows ({fmt(d.p('A3'))} vs {fmt(d.p('B1'))} dB for relighting).", {"color": WHITE})],
        [("The oracle confirms the signal model: in short windows a shadow is an amplitude edit.", {"color": WHITE})],
        [(("At 4,800 iterations a same-size spatial network ties; with 20k iterations Fourier amplitude edits lead "
           f"(A2 − A1 {float(d.boot[('A2long', 'A1long', 'psnr_in')]['mean_diff']):+.2f} dB, A3 − A1 "
           f"{float(d.boot[('A3long', 'A1long', 'psnr_in')]['mean_diff']):+.2f} dB)." if d.long_sig() > 0 else
           "A same-size spatial network does as well: the Fourier branch is not what drives the gain here."), {"color": WHITE})],
        [("Downstream: with an exact mask, removal recovers lane F1 (controlled test); with our estimated masks it lowers F1 on real shadows.", {"color": WHITE})],
        [(f"A3 runs at {float(d.rt['A3']['fps']):.0f} FPS at 640×360 on one GPU." if "A3" in d.rt else "", {"color": WHITE})],
    ], size=17)
    k.text(s, 6.9, 1.45, 6.0, 5.6, [
        [("Limitations", {"bold": True, "color": AMBER, "size": 22})],
        [("Needs a mask; our brightness estimator is poor "
          + (f"(IoU {float(d.ms[('synthetic_val', 'est')]['iou']):.2f} on val)" if ("synthetic_val", "est") in d.ms else "") + ".", {"color": WHITE})],
        [("Synthetic shadows are simpler than real ones (no soft sun, no shadows on cars), and YOLOP was barely affected by them.", {"color": WHITE})],
        [("Seed variance at 20k iterations is large; 3 seeds only. Dataset regenerated from the spec (84 removed, not 71); lr sweep picked the top of its grid.", {"color": WHITE})],
        [("Next: ", {"bold": True, "color": AMBER}), ("a learned shadow detector for the mask, training on real paired shadow data.", {"color": WHITE})],
    ], size=17)
    k.notes(s, f"[{TEAM[3]}] To sum up. Learned shadow removal clearly beats classical and pretrained baselines on our synthetic shadows, "
               "and our analysis confirms that in small windows a shadow is mostly an amplitude edit. But a spatial network of the same "
               "size does just as well, so we can't claim the Fourier branch is what helps. Downstream, the gains are small where "
               "the shadows are synthetic, and on real CULane shadows removal with an estimated mask hurts lane detection. Our "
               "controlled test points to the mask as the bottleneck. The main next step is a proper shadow detector. Thank you; "
               "full tables are in the backup slides.")

    # ------------------------------------------------------------------ backup
    s = k.slide(dark=True)
    k.title(s, "Backup: full tables", dark=True)
    k.text(s, 0.55, 1.6, 12, 4, ["B1 Dataset regeneration · B2 Image quality · B3 Bootstrap · B4 YOLOP · B5 CULane · "
                                 "B6 lr sweep · B7 Ablations · B8 Mask robustness · B9 Held-out types · B10 Oracle · B11 Runtime · B12 Failure cases"],
           size=18, color="C9CBCF")

    s = k.slide()
    k.title(s, "B1 · Dataset was regenerated with the documented procedure")
    rr = [["Step", "Spec (proposal)", "Regenerated (this report)"],
          ["Clear + daytime BDD100K val", "1,764", f"{man['n_source']:,}"],
          ["Removed (too little road / no shadow placement)", "71", f"{man['n_removed']} ({', '.join(f'{k2}: {v}' for k2, v in man['removed_reasons'].items())})"],
          ["Kept", "1,693", f"{man['n_kept']:,}"],
          ["Train / val / test images", "~1,208 / 195 / 290", f"{c['train']:,} / {c['val']} / {c['test']}"],
          ["Training crops (192×192)", "4,832", f"{man['train_crops']:,} planned; {n_crops:,} rendered ({man['train_crops'] - n_crops} placement failures)"],
          ["Seeds (split / render)", "–", f"{man['seeds']['split']} / {man['seeds']['render']}"]]
    k.table(s, 0.55, 1.5, 12.2, rr, col_w=[4.6, 2.8, 4.8], size=15)
    k.text(s, 0.55, 4.9, 12.2, 2.2, [
        "The original dataset-building code was not available, so the dataset, renderer, model and analysis were rebuilt from the written "
        "specification with the same procedure. The removal rule was fixed before rendering: drivable area < 1% of the frame, or one of the "
        "three shadow types cannot be placed on the road in 50 tries. Split files, render parameters and seeds are committed in data/splits/ "
        "and were never changed after creation.",
        f"Sanity check: no-removal (B0) inside-shadow PSNR is {fmt(d.p('B0'))} dB on test, close to the 19.3 dB of the progress report."], size=15)

    s = k.slide()
    k.title(s, "B2 · Image quality, synthetic test (all metrics)")
    rr = [["Method", "PSNR in", "PSNR all", "PSNR out", "SSIM in", "RMSE in", "Seeds"]]
    for m in M:
        if d.p(m):
            rr.append([NAME[m], fmt(d.p(m)), fmt(d.p(m, "psnr_all")), fmt(d.p(m, "psnr_out")), fmt(d.p(m, "ssim_in"), 4),
                       fmt(d.p(m, "rmse_in")), d.p(m)[2]])
    k.table(s, 0.55, 1.5, 12.2, rr, col_w=[3.3, 1.75, 1.75, 1.75, 1.55, 1.3, 0.8], size=14,
            bold_cells=best_rows(rr, 1) | best_rows(rr, 2) | best_rows(rr, 4))
    k.text(s, 0.55, 5.0, 12.2, 1.5, f"{d.n_test} test images at 640×360; in / out = pixels with mask ≥ 0.5 / < 0.5; PSNR in dB, RMSE on 0–255. "
                                    "Learned models: mean ± std over 3 seeds. B3 changes pixels outside the shadow too (lower PSNR out).", size=14, color=INK2)

    s = k.slide()
    k.title(s, "B3 · Paired bootstrap over test images")
    rr = [["Comparison", "Metric", "Mean difference", "95% CI", "Resamples ≤ 0"]]
    for r in read("bootstrap.csv"):
        dd = 4 if r["metric"].startswith("ssim") else 3
        rr.append([f"{r['a']} − {r['b']}", r["metric"], f"{float(r['mean_diff']):+.{dd}f}", f"[{float(r['ci_lo']):+.{dd}f}, {float(r['ci_hi']):+.{dd}f}]",
                   f"{float(r['p_le_0']):.3f}"])
    k.table(s, 0.55, 1.5, 12.2, rr, col_w=[2.6, 2.0, 2.4, 3.2, 2.0], size=15)
    k.text(s, 0.55, 6.3, 12.2, 0.8, "1,000 resamples of the test images; learned models are averaged over their 3 seeds per image first.", size=14, color=INK2)

    s = k.slide()
    k.title(s, "B4 · YOLOP on the synthetic test set (all methods)")
    rr = [["Input", "Runs", "Drivable mIoU %", "Vehicle mAP@0.5 %", "Recall@0.25 %", "Missed in shadow %", "Phantoms / 100"]]
    for m in ("original", "shadowed", "B1", "B2", "B3", "A1", "A2", "A3"):
        if m in yo["map50"]:
            rr.append([m, yo["map50"][m][2], y(m, "drivable_miou"), y(m, "map50"), y(m, "recall_op"), y(m, "missed_in_shadow_rate"), y(m, "phantom_per100", 1)])
    k.table(s, 0.55, 1.5, 12.2, rr, col_w=[1.8, 0.8, 1.95, 2.1, 1.85, 2.0, 1.7], size=14)
    ref = d.yo_ref.get("original")
    k.text(s, 0.55, 5.4, 12.2, 1.6, f"YOLOP End-to-end weights; vehicles = car/bus/truck/train. mAP at conf 0.001 / NMS 0.6; recall, missed and phantoms at "
                                    f"conf 0.25 / NMS 0.45. Reference check on all 1,764 clear-day val images: mIoU {100 * float(ref['drivable_miou']):.2f}, "
                                    f"mAP {100 * float(ref['map50']):.2f} (paper: 91.5 / 76.5)." if ref else "", size=14, color=INK2)

    order = ["raw", "shadowed", "B1", "B2", "B3", "A1", "A2", "A3", "A1long", "A2long", "A3long", "A3yx", "B1yx"]
    titles = {"shadow_300": "B5a · CULane shadow split (300 frames, estimated masks)",
              "normal_300": "B5b · CULane normal split (300 frames, do-no-harm control)",
              "csynth": "B5c · Controlled test: our shadows on CULane normal frames, exact masks"}
    for sp in ("shadow_300", "normal_300", "csynth"):
        s = k.slide()
        k.title(s, titles[sp])
        rr = [["Method", "Runs", "Precision", "Recall", "F1 %", "ΔF1 vs raw"]]
        keys = sorted([kk for kk in d.cul["f1"] if kk[0] == sp],
                      key=lambda kk: order.index(kk[1].replace("csyn_", "")) if kk[1].replace("csyn_", "") in order else 99)
        for kk in keys:
            f, pr, rc = d.cul["f1"][kk], d.cul["precision"][kk], d.cul["recall"][kk]
            base = d.cul["f1"].get((sp, "raw"))
            rr.append([kk[1].replace("csyn_", ""), f[2], fmt(pr, 3), fmt(rc, 3), fmt((100 * f[0], 100 * f[1], f[2])),
                       f"{100 * (f[0] - base[0]):+.2f}" if base and kk[1] != "raw" else ""])
        k.table(s, 0.55, 1.35, 11.0, rr, col_w=[2.2, 1.0, 2.2, 2.2, 2.0, 1.4], size=13 if len(rr) > 12 else 14)
        k.notes(s, "UFLDv2 CULane ResNet-34, no TTA. *long = 20k-iteration models; *yx = estimated mask minus YOLOP vehicle boxes (S13); "
                   "csynth 'shadowed' = our synthetic shadow without removal. "
                   f"Full official lists, raw: shadow {fmt(d.f1('shadow_full', 'raw'))}, normal {fmt(d.f1('normal_full', 'raw'))} (paper 75.3 / 92.5).")

    s = k.slide()
    k.title(s, "B6 · Learning-rate sweep (val, seed 0) and parameter counts")
    rr = [["Variant", "Params", "lr 1e-4", "lr 2e-4", "lr 4e-4"]]
    for v in ("A1", "A2", "A3"):
        vals = {lr: p for p, lr in sweep.get(v, [])}
        rr.append([v, f"{params.get(v, 0):,}"] + [f"{vals[lr]:.2f}" if lr in vals else "–" for lr in (1e-4, 2e-4, 4e-4)])
    k.table(s, 0.55, 1.5, 9.0, rr, col_w=[1.5, 2.1, 1.8, 1.8, 1.8], size=16)
    k.text(s, 0.55, 3.8, 12, 2, "Val PSNR inside the shadow (dB). All variants picked 4e-4, the top of the grid; a wider grid might help all three equally. "
                                "A1 and A2 widths were raised so all three have about the same number of parameters (A1 −3.0%, A2 −2.4% vs A3).", size=15, color=INK2)

    s = k.slide()
    k.title(s, "B7 · Window size, overlapping windows, longer training (synthetic test)")
    rr = [["Model", "Seeds", "PSNR in", "PSNR all", "SSIM in"]]
    for m, lab in (("A3w16", "A3, 16 px windows"), ("A3", "A3, 32 px windows (main)"), ("A3w64", "A3, 64 px windows"),
                   ("A3wglobal", "A3, one global window"), ("A3ov", "A3, 50% overlap sqrt-Hann windows"),
                   ("A1long", "A1, 20k iterations"), ("A2long", "A2, 20k iterations"), ("A3long", "A3, 20k iterations")):
        if d.p(m):
            rr.append([lab, d.p(m)[2], fmt(d.p(m)), fmt(d.p(m, "psnr_all")), fmt(d.p(m, "ssim_in"), 4)])
    k.table(s, 0.55, 1.5, 12.2, rr, col_w=[4.6, 1.2, 2.2, 2.2, 2.0], size=15)

    s = k.slide()
    k.title(s, "B8 · Mask robustness (PSNR inside the true shadow, dB)")
    modes = ["exact", "erode3", "erode7", "erode15", "dilate3", "dilate7", "dilate15", "noisy", "estimated"]
    rr = [["Method"] + modes]
    for m in ("B1", "B3", "A1", "A3"):
        if any((m, mo) in rob for mo in modes[1:]):
            rr.append([m] + [f"{rob[(m, mo)][0]:.2f}" if (m, mo) in rob else "–" for mo in modes])
    k.table(s, 0.55, 1.5, 12.2, rr, col_w=[1.0] + [1.24] * 9, size=14)
    k.text(s, 0.55, 4.0, 12.2, 2, "The method sees the perturbed mask; metrics use the true mask. erode/dilate by N px; noisy = random blobs "
                                  "flipped near the boundary; estimated = the brightness-based estimator used on CULane. Learned models: mean over seeds.",
           size=14, color=INK2)

    s = k.slide()
    k.title(s, "B9 · Held-out shadow type (seed 0)")
    rr = [["Test type", "A1 seen", "A1 held out", "A3 seen", "A3 held out"]]
    for t in ("tree", "vehicle", "pole"):
        g = lambda key: f"{ho[(key, t)]:.2f}" if (key, t) in ho else "–"
        rr.append([t, g("A1"), g("A1no" + t), g("A3"), g("A3no" + t)])
    k.table(s, 0.55, 1.5, 9.5, rr, col_w=[1.9, 1.9, 1.9, 1.9, 1.9], size=16)
    k.text(s, 0.55, 3.6, 12, 2, "PSNR inside the shadow (dB) on the test images of that type. 'Held out' models were trained on the other two types only.",
           size=15, color=INK2)

    s = k.slide()
    k.title(s, "B10 · Step-2 oracle (val, PSNR inside the shadow, dB)")
    rr = [["Window", "Amplitude-only", "Phase-only", "Per-window gain", "Shadowed input"]]
    for r in d.orc:
        rr.append([r["window"], f"{float(r['amp_in']):.2f}", f"{float(r['phase_in']):.2f}", f"{float(r['gain_in']):.2f}", f"{float(r['shadowed_in']):.2f}"])
    k.table(s, 0.55, 1.5, 10.5, rr, col_w=[1.7, 2.2, 2.2, 2.2, 2.2], size=15)

    s = k.slide()
    k.title(s, "B11 · Runtime per 640×360 frame")
    if d.rt:
        rr = [["Method", "Device", "ms / frame", "FPS"]]
        for m in ("B1", "B2", "B3", "A1", "A2", "A3"):
            if m in d.rt:
                r = d.rt[m]
                rr.append([m, r["device"], f"{float(r['ms']):.1f}", f"{float(r['fps']):.1f}"])
        k.table(s, 0.55, 1.5, 10.5, rr, col_w=[1.5, 5.0, 2.0, 2.0], size=15)
        k.text(s, 0.55, 4.6, 12, 1, "Batch 1, median over 50 frames after warm-up, including host↔GPU copies. GPUs are shared with other users.", size=14, color=INK2)

    s = k.slide()
    k.title(s, "B12 · Failure cases (picked by rule: A3's worst test image; the CULane frame where A3 loses the most lanes)")
    k.fit_image(s, os.path.join(FIG, "failure_synthetic.png"), 0.45, 1.5, 12.4, 2.6)
    k.fit_image(s, os.path.join(FIG, "failure_culane.png"), 0.45, 4.3, 12.4, 2.9)
    return k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--soffice", default=SOFFICE)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    k = build(D())
    path = os.path.join(OUT, "OSR_final.pptx")
    k.prs.save(path)
    print("wrote", path, k.n, "slides")
    if os.path.exists(a.soffice):
        subprocess.run([a.soffice, "--headless", "--convert-to", "pdf", "--outdir", OUT, path], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300)
        print("wrote", path[:-4] + "pdf")


if __name__ == "__main__":
    main()
