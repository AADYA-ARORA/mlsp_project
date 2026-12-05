"""Story deck: results/slides/OSR_story.pptx + OSR_story.pdf (16:9, 22 main slides + backup).

Every number on the slides and in the notes is read from results/*.csv / *.json here (or counted from a weights file).
Figures come from scripts/story_mascot.py, scripts/story_figures.py and scripts/story_demo.py.

Usage: python scripts/make_story_deck.py [--no_pdf] [--png DIR]
"""
import argparse
import csv
import json
import os
import subprocess

import numpy as np
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures", "final")
OUT = os.path.join(RES, "slides")
CACHE = os.path.join(ROOT, "runs", "slide_cache_story")
SOFFICE = "/mnt/store/aarora24/mlsp_shadow/lo/opt/libreoffice26.2/program/soffice"
FONT = "Calibri"
SW, SH = 13.333, 7.5
MX = 0.8                      # left/right margin (in)
INK, DARK, BLUE, AMBER = "171A1E", "171A1E", "2B7BD6", "F2B705"
GREY, MUTED, LIGHT, WHITE = "6B7280", "A3A9B1", "D5D9DE", "FFFFFF"
OURS = "A2conv"


# ------------------------------------------------------------------ numbers
def rows(name):
    return list(csv.DictReader(open(os.path.join(RES, name))))


def mean(vals):
    return float(np.mean(vals))


def iq(method, split="test", mode="exact", field="psnr_in"):
    v = [float(r[field]) for r in rows("image_quality.csv")
         if r["method"] == method and r["split"] == split and r["mask_mode"] == mode and r["types"] == "all"]
    return (mean(v), float(np.std(v, ddof=1)) if len(v) > 1 else None, len(v)) if v else None


def yolop(prefix, split, field):
    v = [float(r[field]) for r in rows("yolop.csv")
         if r["split"] == split and (r["method"] == prefix or r["method"].rsplit("_s", 1)[0] == prefix)]
    return (mean(v), len(v)) if v else None


def f1(method_prefix, split):
    v = [float(r["f1"]) for r in rows("culane_f1.csv")
         if r["split"] == split and (r["method"] == method_prefix or r["method"].rsplit("_s", 1)[0] == method_prefix)]
    return (100 * mean(v), len(v)) if v else None


def numbers():
    N = {}
    N["lane_normal"] = f1("raw", "normal_full")[0]
    N["lane_shadow"] = f1("raw", "shadow_full")[0]
    N["n_shadow_full"] = int([r for r in rows("culane_f1.csv") if r["method"] == "raw" and r["split"] == "shadow_full"][0]["n_images"])
    N["n_normal_full"] = int([r for r in rows("culane_f1.csv") if r["method"] == "raw" and r["split"] == "normal_full"][0]["n_images"])
    N["ph_clean_hard"] = yolop("original", "synth_test_hard", "phantom_per100")[0]
    N["ph_in_hard"] = yolop("shadowed", "synth_test_hard", "phantom_per100")[0]
    N["ph_ours_hard"] = yolop(OURS, "synth_test_hard", "phantom_per100")[0]
    N["miou_clean_hard"] = 100 * yolop("original", "synth_test_hard", "drivable_miou")[0]
    N["miou_in_hard"] = 100 * yolop("shadowed", "synth_test_hard", "drivable_miou")[0]
    N["miou_ours_hard"] = 100 * yolop(OURS, "synth_test_hard", "drivable_miou")[0]
    N["ph_in_test"] = yolop("shadowed", "synth_test", "phantom_per100")[0]
    N["ph_ours_test"] = yolop(OURS, "synth_test", "phantom_per100")[0]
    N["lane_csyn_clean"] = f1("raw", "csynth")[0]
    N["lane_csyn_in"] = f1("shadowed", "csynth")[0]
    N["lane_csyn_ours"] = f1("csyn_" + OURS, "csynth")[0]
    N["lane_real_raw"] = f1("raw", "shadow_300")[0]
    N["lane_real_ours"] = f1("robust_silt", "shadow_300")[0]
    N["lane_real_oursest"] = f1(OURS, "shadow_300")[0]
    orc = rows("oracle_windows.csv")
    N["amp8"], N["ph8"] = float(orc[0]["amp_in"]), float(orc[0]["phase_in"])
    N["amp32"], N["ph32"] = [(float(r["amp_in"]), float(r["phase_in"])) for r in orc if r["window"] == "32"][0]
    N["shadowed_val"] = float(orc[0]["shadowed_in"])
    for k, m in (("B0", "B0"), ("B1", "B1"), ("B3", "B3"), ("ours", OURS), ("A1", "A1conv"), ("A3", "A3conv"),
                 ("first", "A3"), ("long", "A3long"), ("clip", "A3clip50")):
        N["psnr_" + k] = iq(m)
    N["psnr_ours_hard"] = iq(OURS, "test_hard")
    N["ssim_ours"] = iq(OURS, field="ssim_in")
    bs = {(r["a"], r["b"], r["metric"], r["split"]): r for r in rows("bootstrap.csv")}
    N["gain_vs_B3"] = float(bs[(OURS, "B3", "psnr_in", "test")]["mean_diff"])
    N["ci_vs_B3"] = (float(bs[(OURS, "B3", "psnr_in", "test")]["ci_lo"]), float(bs[(OURS, "B3", "psnr_in", "test")]["ci_hi"]))
    N["gain_vs_B1"] = float(bs[(OURS, "B1", "psnr_in", "test")]["mean_diff"])
    N["gain_vs_A1"] = float(bs[(OURS, "A1conv", "psnr_in", "test")]["mean_diff"])
    N["gain_vs_A3"] = (float(bs[(OURS, "A3conv", "psnr_in", "test")]["mean_diff"]), float(bs[(OURS, "A3conv", "psnr_in", "test")]["ci_lo"]),
                       float(bs[(OURS, "A3conv", "psnr_in", "test")]["ci_hi"]))
    rt = {r["method"]: r for r in rows("runtime.csv")}
    N["ms_ours"], N["fps_ours"] = float(rt["A2"]["ms"]), float(rt["A2"]["fps"])
    N["ms_B3"], N["fps_B3"] = float(rt["B3"]["ms"]), float(rt["B3"]["fps"])
    N["gpu"] = rt["A2"]["device"]
    tr = {r["name"]: r for r in rows("train_runs.csv")}
    N["params_ours"] = int(tr["A2_lr4e-4_s0"]["params"])
    N["params_A1"] = int(tr["A1_lr4e-4_s0"]["params"])
    N["params_A3"] = int(tr["A3_lr4e-4_s0"]["params"])
    N["params_B3"] = shadowformer_params()
    man = json.load(open(os.path.join(ROOT, "data", "splits", "manifest.json")))
    N["man"] = man
    sel = json.load(open(os.path.join(RES, "final_selection.json")))
    N["dead_phase"] = sel["val_means"]["A3"] - sel["val_means"]["A2"]
    N["dead_gain"] = float(tr["R2gain_A2_20k_lr4e-4_s0"]["val_psnr_in"]) - float(tr["R1_A2_20k_lr4e-4_s0"]["val_psnr_in"])
    N["dead_large"] = float(tr["R2Lc_A2_20k_lr4e-4_s0"]["val_psnr_in"]) - float(tr["R2clip_A2_20k_lr4e-4_s0"]["val_psnr_in"])
    N["params_large"] = int(tr["R2Lc_A2_20k_lr4e-4_s0"]["params"])
    return N


def shadowformer_params():
    import torch
    sd = torch.load(os.path.join(ROOT, "weights", "shadowformer_istdplus.pth"), map_location="cpu", weights_only=False)
    sd = sd.get("state_dict", sd)
    return int(sum(v.numel() for k, v in sd.items() if hasattr(v, "numel") and "relative_position_index" not in k and "attn_mask" not in k))


def f(x, d=1):
    return f"{x:.{d}f}"


# ------------------------------------------------------------------ drawing helpers
def rgb(h):
    return RGBColor.from_string(h)


class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(SW), Inches(SH)
        self.blank = self.prs.slide_layouts[6]

    def slide(self, dark=False, notes=""):
        s = self.prs.slides.add_slide(self.blank)
        s.background.fill.solid()
        s.background.fill.fore_color.rgb = rgb(DARK if dark else WHITE)
        if notes:
            s.notes_slide.notes_text_frame.text = notes
        return s


def text(s, x, y, w, h, runs, size=24, color=INK, bold=False, anchor="top", spacing=None, align="left", name=None):
    """runs: str, or list of paragraphs; a paragraph is a str or a list of (text, {size, color, bold}) runs."""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.auto_size = None
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, 0)
    tf.vertical_anchor = {"top": MSO_ANCHOR.TOP, "middle": MSO_ANCHOR.MIDDLE, "bottom": MSO_ANCHOR.BOTTOM}[anchor]
    paras = runs if isinstance(runs, list) else [runs]
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = PP_ALIGN.LEFT if align == "left" else PP_ALIGN.RIGHT
        if spacing:
            para.space_before = Pt(spacing) if i else Pt(0)
        pr = p if isinstance(p, list) else [(p, {})]
        for t, o in pr:
            r = para.add_run()
            r.text = t
            fo = r.font
            fo.name = FONT
            fo.size = Pt(o.get("size", size))
            fo.bold = o.get("bold", bold)
            fo.color.rgb = rgb(o.get("color", color))
    return tb


def jpg(path, max_w=2600, q=90):
    os.makedirs(CACHE, exist_ok=True)
    out = os.path.join(CACHE, os.path.basename(path).rsplit(".", 1)[0] + ".jpg")
    im = Image.open(path).convert("RGB")
    if im.width > max_w:
        im = im.resize((max_w, round(im.height * max_w / im.width)), Image.LANCZOS)
    im.save(out, quality=q)
    return out


def pic(s, path, x, y, w=None, h=None, crop=None, keep_png=False, name=None):
    p = path if keep_png or path.endswith(".jpg") else jpg(path)
    kw = {}
    if w is not None:
        kw["width"] = Inches(w)
    if h is not None:
        kw["height"] = Inches(h)
    sh = s.shapes.add_picture(p, Inches(x), Inches(y), **kw)
    if crop:
        sh.crop_left, sh.crop_right, sh.crop_top, sh.crop_bottom = crop
    if name:
        sh.name = name
    return sh


def fill_crop(s, path, x, y, w, h, cx=0.5, cy=0.5, keep_png=False):
    """Place an image filling (x, y, w, h) exactly, cropping the excess around the focus (cx, cy) in [0, 1]."""
    im = Image.open(path)
    ia, ba = im.width / im.height, w / h
    l = r = t = b = 0.0
    if ia > ba:                       # too wide: crop sides
        keep = ba / ia
        l = min(max(cx - keep / 2, 0), 1 - keep)
        r = 1 - keep - l
    else:
        keep = ia / ba
        t = min(max(cy - keep / 2, 0), 1 - keep)
        b = 1 - keep - t
    return pic(s, path, x, y, w, h, crop=(l, r, t, b), keep_png=keep_png)


def rect(s, x, y, w, h, color, shape=MSO_SHAPE.RECTANGLE, transparency=None, radius=None):
    sh = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = rgb(color)
    sh.line.fill.background()
    sh.shadow.inherit = False
    if radius is not None and shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        sh.adjustments[0] = radius
    if transparency is not None:
        from pptx.oxml.ns import qn
        sf = sh.fill._xPr.find(qn("a:solidFill"))
        clr = sf[0]
        a = clr.makeelement(qn("a:alpha"), {"val": str(int((1 - transparency) * 100000))})
        clr.append(a)
    return sh


def arrow(s, x1, y, x2, color=MUTED, width=3.0):
    from pptx.enum.shapes import MSO_CONNECTOR
    from pptx.oxml.ns import qn
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y), Inches(x2), Inches(y))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(width)
    ln = c.line._get_or_add_ln()
    tail = ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"})
    ln.append(tail)
    return c


def table(s, x, y, w, data, col_w, size=14, highlight=None, row_h=0.36):
    """Plain typographic table: bold header, thin grey rules, no fills; highlight = row index (1-based body) in blue bold."""
    from pptx.oxml.ns import qn
    nr, nc = len(data), len(data[0])
    gt = s.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
    t = gt.table
    tblPr = t._tbl.tblPr
    for attr in ("firstRow", "bandRow"):
        tblPr.set(attr, "0")
    sid = tblPr.find(qn("a:tableStyleId"))
    if sid is not None:
        sid.text = "{5940675A-B579-460E-94D1-54222C63F5DA}"   # "No Style, Table Grid" -> overridden by explicit borders below
    for j, cw in enumerate(col_w):
        t.columns[j].width = Inches(cw)
    for i in range(nr):
        t.rows[i].height = Inches(row_h)
        for j in range(nc):
            c = t.cell(i, j)
            c.fill.background()
            c.margin_left = c.margin_right = Inches(0.06)
            c.margin_top = c.margin_bottom = Inches(0.02)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = c.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.RIGHT if (j > 0 and _numeric_col(data, j)) else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = str(data[i][j])
            r.font.name = FONT
            r.font.size = Pt(size)
            hl = highlight is not None and i == highlight
            r.font.bold = i == 0 or hl
            r.font.color.rgb = rgb(BLUE if hl else (GREY if i == 0 else INK))
            tcPr = c._tc.get_or_add_tcPr()
            for side in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
                ln = tcPr.makeelement(qn(side), {"w": str(12700 if (side == "a:lnB" and i == 0) else 6350)})
                show = side == "a:lnB" or (side == "a:lnT" and i == 0)
                if show:
                    sf = ln.makeelement(qn("a:solidFill"), {})
                    sc = sf.makeelement(qn("a:srgbClr"), {"val": (GREY if i == 0 and side == "a:lnB" else LIGHT)})
                    sf.append(sc)
                    ln.append(sf)
                else:
                    ln.append(ln.makeelement(qn("a:noFill"), {}))
                tcPr.append(ln)
    return gt


def _numeric_col(data, j):
    import re
    vals = [str(r[j]) for r in data[1:] if str(r[j]) not in ("", "–")]
    return bool(vals) and all(re.match(r"^[-+−]?[0-9][0-9,.]*", v) for v in vals)


def backup_title(s, t):
    text(s, MX, 0.55, SW - 2 * MX, 0.6, t, 28, INK, True)


# ------------------------------------------------------------------ slides
NHTSA_URL = "https://static.nhtsa.gov/odi/inv/2022/INCLA-PE22002-25796.pdf"


def build(N):
    d = Deck()
    man = N["man"]
    P = N["psnr_ours"][0]

    # 1 -------------------------------------------------------------- Meet our friend
    s = d.slide(True, notes="\n".join([
        "Opening. A self-driving car is our running character; the talk follows it from scared to fixed.",
        "Project: Fourier-domain shadow removal for driving scenes (MLSP course project).",
        "Story in four parts: the problem, our idea, the proof, back to the car.",
        "The car illustrations are drawn for this deck (original artwork)."]))
    pic(s, os.path.join(FIG, "car_happy_intro.png"), 0, 0, SW, SH, keep_png=True)
    text(s, MX, 0.75, 7.2, 0.95, "Meet our friend.", 54, WHITE, True)
    text(s, MX, 1.75, 7.2, 0.45, "Fourier-Domain Shadow Removal for Driving Scenes", 22, "C9CDD2")
    text(s, MX, 2.2, 7.2, 0.4, "Aadya Arora · Susim Roy · Suchir Kohli · Guoshan Wang", 20, "8A9099")

    # 2 -------------------------------------------------------------- scared
    s = d.slide(True, notes="\n".join([
        "Shadows on the road can look like obstacles to a perception stack: a dark shape with a sharp edge.",
        "The car brakes for something that is not there (a 'phantom' obstacle).",
        "Next slide: this is not only a cartoon; drivers have reported it."]))
    pic(s, os.path.join(FIG, "car_scared.png"), 0, 0, SW, SH, keep_png=True)
    text(s, MX, 0.75, 6.0, 1.7, ["Our friend is", "scared of shadows."], 48, WHITE, True)

    # 3 -------------------------------------------------------------- NHTSA
    s = d.slide(False, notes="\n".join([
        "Source: NHTSA Office of Defects Investigation, PE22002 closing report: " + NHTSA_URL,
        "Owner complaints described sudden braking with no vehicle ahead; speed dropping 10-20 mph within 1-3 s; "
        "conditions described included sunny days with shadows on the roadway.",
        "About 695,000 vehicles were covered by the investigation.",
        "Careful wording if asked: NHTSA reports what the complaints describe; shadows are not a proven cause. "
        "The investigation was closed in 2026 without a recall.",
        "Why it matters for us: shadows are a known, real-world trigger for perception errors, which motivates removing them."]))
    text(s, MX, 1.75, 6.2, 0.4, "What drivers reported to NHTSA", 22, GREY)
    text(s, MX, 2.3, 6.1, 3.6, [[("“", {"color": AMBER}), ("sunny conditions with shadows on the roadway", {}),
                                  ("”", {"color": AMBER})]], 54, INK, True)
    facts = [([("695,000", {})], "cars investigated"), ([("10–20", {}), (" mph", {"size": 40})], "sudden drop in 1–3 s"),
             ([("0", {})], "vehicles ahead")]
    y = 0.75
    for big, small in facts:
        text(s, 7.75, y, 5.2, 1.2, [big], 80, INK, True)
        text(s, 7.8, y + 1.22, 4.9, 0.45, small, 22, GREY)
        y += 2.1

    # 4 -------------------------------------------------------------- what the car sees
    s = d.slide(False, notes="\n".join([
        "One hard-shadow test image: YOLOP reports a vehicle (red box) inside a pole shadow where there is no vehicle.",
        f"Across the hard-shadow test set (288 images, darker shadows): {f(N['ph_in_hard'])} phantom detections per 100 images on the shadowed input "
        f"(clean images: {f(N['ph_clean_hard'])}).",
        "Phantom = a YOLOP vehicle box with IoU < 0.3 to every ground-truth vehicle and more than half of it inside the shadow (conf 0.25).",
        "Example picked by rule: a phantom on the input and none on our output (results/figures/final/selection.md).",
        "Synthetic shadows on real BDD100K photos: we know the shadow-free truth, so we can measure exactly."]))
    fill_crop(s, os.path.join(FIG, "phantom_input.png"), 0, 0, 8.4, SH, cx=0.36)
    text(s, 9.0, 0.85, 3.7, 1.6, ["What the", "car sees."], 48, INK, True)
    text(s, 9.0, 3.05, 3.9, 1.6, f(N["ph_in_hard"]), 110, AMBER, True)
    text(s, 9.05, 4.75, 3.7, 1.2, "fake obstacles per 100 images under dark shadows", 22, GREY)

    # 5 -------------------------------------------------------------- roads grid
    s = d.slide(True, notes="\n".join([
        "Four real frames from the CULane shadow category (tree avenue, overpass, wall, van and trees). Unmodified.",
        f"Same lane detector (UFLDv2, ResNet-34, CULane weights): F1 {f(N['lane_normal'])} on the normal split "
        f"({N['n_normal_full']:,} frames) vs {f(N['lane_shadow'])} on the shadow split ({N['n_shadow_full']} frames).",
        "This is the official CULane split; the drop is not only shadows (shadow frames are also harder scenes), but shadows are the defining factor of that split.",
        "Message: shadows are common and they hurt real perception models."]))
    gw, gh, g = SW / 2, SH / 2, 0.03
    for i in range(4):
        x, y = (i % 2) * gw, (i // 2) * gh
        fill_crop(s, os.path.join(FIG, f"roads_{i + 1}.jpg"), x + (g if i % 2 else 0), y + (g if i // 2 else 0), gw - g, gh - g,
                  cx=0.5, cy=0.5)
    rect(s, 0.6, 5.55, 9.6, 1.25, DARK, MSO_SHAPE.ROUNDED_RECTANGLE, transparency=0.12, radius=0.12)
    text(s, 0.95, 5.55, 9.2, 1.25, [[("Lanes found: ", {}), (f(N["lane_normal"]), {}), (" → ", {}),
                                     (f(N["lane_shadow"]), {"color": AMBER}), (" in shadow.", {})]], 40, WHITE, True, anchor="middle")

    # 6 -------------------------------------------------------------- question
    s = d.slide(False, notes="\n".join([
        "Turn to the 'why'. Before fixing shadows, ask what a shadow does to an image.",
        "Physical model we use: a shadow multiplies the light falling on the road (per colour channel) by a factor k < 1 inside the shadow.",
        "Next slide answers it in the Fourier domain."]))
    text(s, MX, 0.85, 7.0, 2.4, ["What is a shadow,", "really?"], 54, INK, True)
    pic(s, os.path.join(FIG, "car_thinking.png"), SW - 7.6, SH - 7.6 * 9 / 16, 7.6, keep_png=True)

    # 7 -------------------------------------------------------------- why fourier
    s = d.slide(False, notes="\n".join([
        "Take a small window of road inside a shadow (amber square, 32 x 32 pixels).",
        "Fourier transform splits the window into amplitude (how strong each pattern is) and phase (where the patterns are).",
        "Plots: the 16 strongest frequencies of the window. The shadow scales the amplitudes down (grey dots below the line); "
        "the phase does not move (dots stay on the line). Our output (blue) lands back on the clean values.",
        "Locally the shadow factor is nearly constant, and multiplying by a constant scales the amplitude and leaves the phase.",
        "Window chosen by a rule (most textured window fully inside a shadow core), see selection.md."]))
    text(s, MX, 0.55, SW - 2 * MX, 0.8, "Locally, a shadow is just an amplitude change.", 40, INK, True)
    pic(s, os.path.join(FIG, "why_fourier.png"), MX, 1.6, 11.4)

    # 8 -------------------------------------------------------------- oracle
    s = d.slide(False, notes="\n".join([
        "Oracle test on the validation set (194 images): we know the clean image, so we can fix only one part of the spectrum.",
        f"8-pixel windows: putting back only the clean amplitude gives {f(N['amp8'])} dB inside the shadow; "
        f"only the clean phase gives {f(N['ph8'])} dB (the shadowed input itself is {f(N['shadowed_val'])} dB).",
        f"At 32-pixel windows (what our model uses) amplitude-only still gives {f(N['amp32'])} dB vs {f(N['ph32'])} dB for phase-only.",
        "The advantage shrinks as the window grows: globally a shadow is not a pure amplitude change. Hence short windows.",
        "PSNR inside shadow: computed only over shadow pixels (mask >= 0.5), higher is better."]))
    pic(s, os.path.join(FIG, "oracle.png"), 0.45, 1.2, 8.3)
    text(s, 9.15, 1.0, 3.9, 1.4, [[(f(N["amp8"]), {}), (" dB", {"size": 40})]], 96, BLUE, True)
    text(s, 9.2, 2.45, 3.7, 0.9, "fixing only the amplitude", 22, INK)
    text(s, 9.15, 3.9, 3.9, 1.4, [[(f(N["ph8"]), {}), (" dB", {"size": 40})]], 96, MUTED, True)
    text(s, 9.2, 5.35, 3.7, 0.9, "fixing only the phase", 22, GREY)

    # 9 -------------------------------------------------------------- what models miss
    s = d.slide(False, notes="\n".join([
        "CNNs see a small neighbourhood per layer; a large shadow needs many layers before the model sees its whole extent.",
        f"Transformers (e.g. ShadowFormer, {N['params_B3'] / 1e6:.1f}M parameters, {f(N['ms_B3'], 0)} ms per 640x360 frame on our GPU) "
        "see globally but are heavy and know nothing about how shadows form.",
        "A Fourier layer sees the whole window in one step (every frequency mixes all pixels of the window), and the shadow model "
        "(amplitude scaling) is built into what it edits.",
        f"Ours: {N['params_ours'] / 1e6:.2f}M parameters, {f(N['ms_ours'], 0)} ms per frame ({N['gpu']})."]))
    text(s, MX, 0.8, 8, 0.45, "What modern models miss", 22, GREY)
    rows_ = [("CNNs", "see only locally", MUTED, MUTED, 44, 24), ("Transformers", "heavy, no physics", MUTED, MUTED, 44, 24),
             ("Fourier", "sees the whole window in one step, physics built in", BLUE, INK, 54, 28)]
    y = 1.7
    for term, meaning, c1, c2, s1, s2 in rows_:
        text(s, MX, y, 4.6, 1.0, term, s1, c1, True)
        text(s, 5.6, y + (0.2 if s1 == 44 else 0.18), 6.9, 1.2, meaning, s2, c2, s1 == 54)
        y += 1.55 if s1 == 44 else 1.7

    # 10 ------------------------------------------------------------- U-Net
    s = d.slide(False, notes="\n".join([
        "Backbone: a small U-Net. Going down, the image is seen at coarser scales, so deep levels see large shadows and top levels small ones.",
        "Skip connections carry fine detail across.",
        "Residual: the network outputs only a correction that is added to the input; outside the shadow it can simply output zero.",
        "Inside each block we edit the Fourier amplitude of 32 x 32 windows (next slide)."]))
    text(s, MX, 0.55, SW - 2 * MX, 1.5, "A U-Net sees shadows big and small, and only predicts the correction.", 40, INK, True)
    pic(s, os.path.join(FIG, "unet_simple.png"), 1.6, 2.25, 10.0)

    # 11 ------------------------------------------------------------- architecture
    s = d.slide(True, notes="\n".join([
        "Full model. Input: shadowed image + shadow map. Each Fourier block: split into 32 x 32 windows, rFFT2, predict a bounded "
        "amplitude correction from the features and the mask, inverse FFT; phase is left unchanged.",
        f"Parameters: {N['params_ours']:,} (Ours, amplitude only). Same-size comparisons: spatial-only A1 {N['params_A1']:,}, "
        f"amplitude + phase A3 {N['params_A3']:,}.",
        "Training: 50k iterations, Adam lr 4e-4, gradient clipping 1.0 with 1k warm-up, synthetic shadows on BDD100K crops.",
        "Same shadow map is given to every method we compare."]))
    fw = 12.0
    fh = fw * 1690 / 3200
    fx, fy = (SW - fw) / 2, (SH - fh) / 2
    rect(s, fx - 0.25, fy - 0.25, fw + 0.5, fh + 0.5, WHITE, MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
    pic(s, os.path.join(RES, "figures", "architecture_v2.png"), fx, fy, fw)

    # 12 ------------------------------------------------------------- what we did
    c = man["counts"]
    s = d.slide(False, notes="\n".join([
        f"Data: {man['n_source']:,} clear-day BDD100K validation photos; {man['n_removed']} removed (too little road or no place for a shadow) "
        f"-> {man['n_kept']:,} images, split {c['train']:,} / {c['val']} / {c['test']} (train / val / test), fixed seeds.",
        "We paint physically based shadows onto them (tree canopy, pole/overpass, vehicle), in linear RGB, so the clean image is the ground truth.",
        "Three tests: image quality inside the shadow (PSNR, SSIM); does a driving model (YOLOP) still find cars and road; "
        "does a lane detector (UFLDv2) still find lanes, on synthetic and on real CULane shadows.",
        "Every method gets exactly the same shadow map; tuning on validation only, test touched once after the model choice was frozen."]))
    stages = [(f"{man['n_kept']:,}", "road images"), (str(len(man["types"])), "shadow types"), ("3", "tests")]
    xs = [MX, 5.85, 8.25]
    for (big, small), x in zip(stages, xs):
        text(s, x, 1.0, 3.6, 1.6, big, 110, INK if big != "3" or small != "tests" else BLUE, True)
        text(s, x + 0.05, 2.7, 3.4, 0.5, small, 24, GREY)
    for x1, x2 in ((4.65, 5.55), (6.85, 7.95)):
        arrow(s, x1, 1.95, x2)
    text(s, 8.3, 3.35, 4.0, 1.4, ["image quality", "cars and road", "lanes"], 22, INK, spacing=4)
    text(s, MX, 5.6, SW - 2 * MX, 0.9, "Same shadow map for every method.", 44, INK, True)

    # 13 ------------------------------------------------------------- grid synthetic
    s = d.slide(False, notes="\n".join([
        "Four test images (vehicle, pole, two tree shadows). Columns: input, the shadow map every method receives, our output, the true shadow-free image.",
        "Selection rule (written before looking at outputs of other methods): shadow > 4% of the image, one connected region "
        "covering > 70% of the mask, our inside-shadow PSNR above the test median; then the clearest of those by eye. "
        "Rule and image IDs: results/figures/final/selection.md.",
        f"Test-set average for Ours: {f(P, 2)} ± {f(N['psnr_ours'][1], 2)} dB inside the shadow (3 seeds)."]))
    gh_ = 6.6
    _im = Image.open(os.path.join(FIG, "grid_synthetic.png"))
    gw_ = gh_ * _im.width / _im.height
    pic(s, os.path.join(FIG, "grid_synthetic.png"), (SW - gw_) / 2, 0.45, gw_)

    # 14 ------------------------------------------------------------- grid real
    s = d.slide(False, notes="\n".join([
        "Real CULane frames with real shadows. Here nobody gives us the shadow map: it comes from a pretrained shadow detector (SILT).",
        "Model: the mask-robust version of Ours (trained with noisy masks), chosen on held-out CULane frames.",
        "Frames picked by eye where the detector's map follows the road shadows; they illustrate, they are not a score.",
        f"Honest number: on the 300-frame CULane shadow test list, lane F1 is {f(N['lane_real_raw'])} raw vs {f(N['lane_real_ours'])} after removal "
        "with detector masks. The shadow map is the remaining limit (more in backup)."]))
    gw2 = SW - 2 * MX
    text(s, MX, 0.6, 8, 0.8, "Real roads.", 44, INK, True)
    pic(s, os.path.join(FIG, "grid_real.png"), MX, 1.75, gw2)

    # 15 ------------------------------------------------------------- metrics
    s = d.slide(False, notes="\n".join([
        "PSNR (dB): pixel accuracy against the shadow-free truth, measured inside the shadow; +3 dB is roughly half the squared error.",
        "SSIM: structural similarity (0-1), inside the shadow.",
        "mIoU: YOLOP drivable-area segmentation overlap with the label (road found).",
        "mAP@0.5: YOLOP vehicle detection quality (cars found).",
        "Lane F1: CULane lane matching (IoU 0.5 on 30-px-wide lanes).",
        "Phantom rate: YOLOP vehicle boxes inside the shadow with no real vehicle, per 100 images."]))
    text(s, MX, 0.8, 8, 0.45, "What we measure", 22, GREY)
    pairs = [("PSNR", "pixel accuracy"), ("SSIM", "structure"), ("mIoU", "road found"),
             ("mAP", "cars found"), ("Lane F1", "lanes found"), ("Phantom rate", "fake obstacles")]
    for i, (term, mean_) in enumerate(pairs):
        col, row = i // 3, i % 3
        x = MX + col * 6.0
        y = 1.75 + row * 1.6
        text(s, x, y, 5.6, 0.8, term, 44, INK, True)
        text(s, x + 0.02, y + 0.8, 5.6, 0.5, mean_, 24, GREY)

    # 16 ------------------------------------------------------------- journey
    s = d.slide(False, notes="\n".join([
        "Inside-shadow PSNR on the synthetic test set (288 images; learned models mean of 3 seeds).",
        f"Input {f(N['psnr_B0'][0])} -> classical relighting {f(N['psnr_B1'][0])} -> our first model (4,800 iterations) {f(N['psnr_first'][0])}, "
        f"where it plateaued -> longer training (20k) {f(N['psnr_long'][0])} -> gradient clipping + warm-up at 50k {f(N['psnr_clip'][0])} -> "
        f"more shadow types in training {f(N['psnr_A3'][0])} -> amplitude-only edits {f(P)}.",
        f"Dead ends (validation, same budget): RGB-gain output head {N['dead_gain']:+.1f} dB, larger model ({N['params_large'] / 1e6:.2f}M) "
        f"{N['dead_large']:+.1f} dB, editing phase as well {N['dead_phase']:+.1f} dB.",
        "All choices were made on validation; the final model was frozen before any test run (results/final_selection.md).",
        f"Amplitude-only vs amplitude+phase on test: {N['gain_vs_A3'][0]:+.2f} dB, 95% CI [{N['gain_vs_A3'][1]:+.2f}, {N['gain_vs_A3'][2]:+.2f}] "
        "(small; the main gains come from training)."]))
    text(s, MX, 0.5, SW - 2 * MX, 0.8, "What worked, and what didn't.", 40, INK, True)
    jw = 11.2
    pic(s, os.path.join(FIG, "journey.png"), (SW - jw) / 2, 1.45, jw)

    # 17 ------------------------------------------------------------- sota
    s = d.slide(False, notes="\n".join([
        f"Inside-shadow PSNR, synthetic test: input {f(N['psnr_B0'][0])}, classical relighting {f(N['psnr_B1'][0])}, "
        f"ShadowFormer {f(N['psnr_B3'][0])}, Ours {f(P, 2)} ± {f(N['psnr_ours'][1], 2)} (3 seeds).",
        f"Ours − ShadowFormer: {N['gain_vs_B3']:+.1f} dB, paired bootstrap 95% CI [{N['ci_vs_B3'][0]:+.1f}, {N['ci_vs_B3'][1]:+.1f}].",
        f"Size: {N['params_ours'] / 1e6:.2f}M vs {N['params_B3'] / 1e6:.1f}M parameters ({N['params_B3'] / N['params_ours']:.1f}x). "
        f"Speed: {f(N['ms_ours'])} vs {f(N['ms_B3'])} ms per 640x360 frame ({N['ms_B3'] / N['ms_ours']:.1f}x), {N['gpu']}.",
        "If asked: ShadowFormer is a pretrained state-of-the-art transformer (ISTD+ weights); it was not retrained on our road data. "
        "It gets the same image and the same shadow map.",
        f"Hard-shadow test (darker shadows): Ours {f(N['psnr_ours_hard'][0])} dB."]))
    pic(s, os.path.join(FIG, "sota.png"), MX, 1.0, 8.2)
    text(s, 9.1, 1.25, 3.9, 1.4, [[(f"+{N['gain_vs_B3']:.1f}", {}), (" dB", {"size": 40})]], 80, BLUE, True)
    text(s, 9.15, 2.6, 3.7, 0.5, "over ShadowFormer", 24, INK)
    text(s, 9.1, 3.75, 3.9, 2.4, [f"{int(N['params_B3'] / N['params_ours'])}× smaller.", f"{int(N['ms_B3'] / N['ms_ours'])}× faster."],
         44, INK, True, spacing=6)

    # 18 ------------------------------------------------------------- demo
    s = d.slide(True, notes="\n".join([
        "Demo, about 40 s (also results/demo/osr_demo_final.mp4).",
        "Three synthetic examples: input, the shadow map (blue), a wipe to our output, then ours next to the ground truth.",
        "Phantom example: YOLOP's phantom box (red) disappears after removal.",
        "One real CULane frame: detector shadow map, then our output; UFLDv2 lanes on both.",
        "If the video does not play: click it, or open the mp4 file."]))
    demo = os.path.join(RES, "demo", "osr_demo_final.mp4")
    poster = os.path.join(RES, "demo", "poster_final.png")
    s.shapes.add_movie(demo, 0, 0, Inches(SW), Inches(SH), poster_frame_image=jpg(poster, 1920, 92), mime_type="video/mp4")

    # 19 ------------------------------------------------------------- phantom gone
    s = d.slide(False, notes="\n".join([
        f"Hard-shadow synthetic test, YOLOP: phantom obstacles {f(N['ph_in_hard'])} -> {f(N['ph_ours_hard'])} per 100 images "
        f"(clean images {f(N['ph_clean_hard'])}); drivable-road mIoU {f(N['miou_in_hard'])} -> {f(N['miou_ours_hard'])} (clean {f(N['miou_clean_hard'])}).",
        f"Lanes: our shadows painted on CULane normal frames, exact masks: lane F1 {f(N['lane_csyn_in'])} -> {f(N['lane_csyn_ours'])} "
        f"(clean {f(N['lane_csyn_clean'])}).",
        f"Original (lighter) test set: phantoms {f(N['ph_in_test'])} shadowed vs {f(N['ph_ours_test'])} ours, i.e. no gain there; reported in backup.",
        "These are under our synthetic shadows with exact shadow maps. On real roads the shadow map is the remaining limit: "
        f"CULane shadow test F1 {f(N['lane_real_raw'])} raw vs {f(N['lane_real_ours'])} with detector masks."]))
    text(s, MX, 0.5, SW - 2 * MX, 0.8, "The phantom is gone.", 44, INK, True)
    pw = SW - 2 * MX
    pic(s, os.path.join(FIG, "phantom_before_after.png"), MX, 1.4, pw)
    trio = [("fake obstacles", N["ph_in_hard"], N["ph_ours_hard"]), ("road found", N["miou_in_hard"], N["miou_ours_hard"]),
            ("lanes found", N["lane_csyn_in"], N["lane_csyn_ours"])]
    for i, (lab, a_, b_) in enumerate(trio):
        x = MX + i * 4.1
        text(s, x, 5.45, 3.9, 0.9, [[(f(a_), {"color": MUTED}), ("  →  ", {"color": MUTED, "size": 32}), (f(b_), {"color": BLUE})]], 48, INK, True)
        text(s, x + 0.02, 6.35, 3.6, 0.45, lab, 22, GREY)

    # 20 ------------------------------------------------------------- happy end
    s = d.slide(True, notes="\n".join([
        "Back to our car: with the shadow removed, it drives through the same shadow without braking.",
        "Fair caveat: in our tests this holds with a good shadow map; better real-world shadow maps are the next step."]))
    pic(s, os.path.join(FIG, "car_happy_end.png"), 0, 0, SW, SH, keep_png=True)
    text(s, 3.9, 0.75, 5.6, 1.8, ["Our friend isn't", "scared anymore."], 48, WHITE, True)

    # 21 ------------------------------------------------------------- findings
    s = d.slide(False, notes="\n".join([
        f"1. Oracle: amplitude-only repair {f(N['amp8'])} dB vs phase-only {f(N['ph8'])} dB (8-px windows, validation).",
        f"2. Ours {f(P, 2)} ± {f(N['psnr_ours'][1], 2)} dB inside the shadow on the synthetic test; {N['gain_vs_B3']:+.1f} dB over ShadowFormer "
        f"(95% CI [{N['ci_vs_B3'][0]:+.1f}, {N['ci_vs_B3'][1]:+.1f}]), {N['gain_vs_B1']:+.1f} dB over classical relighting, "
        f"{N['gain_vs_A1']:+.1f} dB over a same-size spatial-only network.",
        f"3. {N['params_ours']:,} parameters, {f(N['ms_ours'])} ms / {f(N['fps_ours'], 0)} FPS at 640x360 ({N['gpu']}).",
        "Limits: synthetic shadows for training and scoring; on real roads results depend on the shadow detector."]))
    text(s, MX, 0.8, 8, 0.45, "Major findings", 22, GREY)
    lines = [[("Locally, shadows live in the ", {}), ("Fourier amplitude.", {"color": BLUE})],
             [(f"{f(P)} dB", {"color": BLUE}), (f", +{N['gain_vs_B3']:.1f} dB over the state of the art.", {})],
             [(f"{N['params_ours'] / 1e6:.1f}M parameters, {f(N['fps_ours'], 0)} FPS.", {"color": BLUE})]]
    ys = [1.7, 3.2, 4.7]
    hs = [1.0, 1.0, 1.0]
    for ln, y, h in zip(lines, ys, hs):
        text(s, MX, y, 11.5, h, [ln], 40, INK, True)

    # 22 ------------------------------------------------------------- conclusion
    s = d.slide(True, notes="\n".join([
        "What is missing for real cars: the shadow map. A detector trained on generic photos marks dark cars and the hood as shadow; "
        "on CULane that cost lane F1. A road-specific shadow detector (or training the two jointly on road data) is the next step.",
        "Thank the audience; take questions (backup slides follow: tables, examples, runtime, sources)."]))
    text(s, MX, 1.4, 11.5, 1.8, ["Next: a road-specific shadow detector", "for real-world masks."], 40, "C9CDD2", True)
    text(s, MX, 3.9, 11, 1.6, "Thank you.", 110, WHITE, True)

    # ---------------------------------------------------------------- backup
    s = d.slide(False, notes="Backup slides for questions.")
    text(s, MX, 2.9, 8, 1.2, "Backup", 54, INK, True)

    # image quality table
    s = d.slide(False, notes="Synthetic test, 288 images, exact masks. Learned models: mean ± std over 3 seeds (50k iterations). "
                "Hard test = same images with darker shadows (k 0.15-0.4), added after the progress report. Source: results/image_quality.csv.")
    backup_title(s, "Image quality, synthetic test (inside the shadow)")
    items = [("Input (no removal)", "B0"), ("Classical relighting", "B1"), ("Fourier amplitude swap", "B2"), ("ShadowFormer (pretrained)", "B3"),
             ("Spatial-only U-Net (A1)", "A1conv"), ("Amplitude + phase (A3)", "A3conv"), ("Ours: amplitude only (A2)", OURS),
             ("Ours, mask-robust training", "robust"), ("Ours, joint mask prediction", "joint")]
    data = [["Method", "Seeds", "PSNR (dB)", "SSIM", "Hard test PSNR (dB)", "Estimated mask PSNR (dB)"]]
    hl = None
    for lab, m in items:
        a, sm, h, e = iq(m), iq(m, field="ssim_in"), iq(m, "test_hard"), iq(m, mode="estimated")
        fm = (lambda t, d_=2: "–" if t is None else (f"{t[0]:.{d_}f} ± {t[1]:.{d_}f}" if t[1] is not None else f"{t[0]:.{d_}f}"))
        data.append([lab, a[2], fm(a), fm(sm, 4), fm(h), fm(e)])
        if m == OURS:
            hl = len(data) - 1
    table(s, MX, 1.5, SW - 2 * MX, data, [3.6, 0.9, 1.85, 1.85, 2.0, 1.53], 15, hl, 0.42)

    # YOLOP
    s = d.slide(False, notes="YOLOP End-to-end weights; vehicles = car/bus/truck/train. Phantom = box with IoU < 0.3 to every GT vehicle and > 50% in shadow "
                "(conf 0.25). Missed-in-shadow = GT vehicles in shadow not detected. Source: results/yolop.csv.")
    backup_title(s, "YOLOP on synthetic shadows")
    data = [["Test set", "Image", "Road mIoU (%)", "Vehicle mAP@0.5 (%)", "Missed in shadow (%)", "Phantoms / 100"]]
    hl = []
    for split, sl in (("synth_test_hard", "Hard"), ("synth_test", "Original")):
        for lab, m in (("Clean", "original"), ("Shadowed", "shadowed"), ("Classical relighting", "B1"), ("ShadowFormer", "B3"),
                       ("Ours", OURS)):
            g = lambda fld, sc=100: yolop(m, split, fld)
            data.append([sl, lab, f(100 * g("drivable_miou")[0], 2), f(100 * g("map50")[0], 2),
                         f(100 * g("missed_in_shadow_rate")[0], 1), f(g("phantom_per100")[0], 2)])
    table(s, MX, 1.5, SW - 2 * MX, data, [1.6, 2.9, 1.7, 2.1, 2.0, 1.43], 15, None, 0.42)

    # CULane
    s = d.slide(False, notes="UFLDv2 ResNet-34 (CULane weights). 'Synthetic' = our shadows on CULane normal frames with exact masks. "
                "Real shadow / normal = fixed 300-frame subsets of the official lists. Detector masks = SILT. Source: results/culane_f1.csv.")
    backup_title(s, "Lane detection (CULane, F1 %)")
    data = [["Setting", "Method", "F1 (%)", "Δ vs input"]]
    spec = [("Official lists", "Normal split, raw", "raw", "normal_full"), ("Official lists", "Shadow split, raw", "raw", "shadow_full"),
            ("Synthetic shadows", "Clean frames", "raw", "csynth"), ("Synthetic shadows", "Shadowed input", "shadowed", "csynth"),
            ("Synthetic shadows", "Ours (exact masks)", "csyn_" + OURS, "csynth"),
            ("Real shadows (300)", "Input", "raw", "shadow_300"), ("Real shadows (300)", "Ours + brightness mask", OURS, "shadow_300"),
            ("Real shadows (300)", "Ours mask-robust + detector mask", "robust_silt", "shadow_300"),
            ("Real shadows (300)", "Classical relighting + detector mask", "B1_silt", "shadow_300"),
            ("Real shadows (300)", "ShadowFormer + detector mask", "B3_silt", "shadow_300"),
            ("Real normal (300)", "Input", "raw", "normal_300"), ("Real normal (300)", "Ours mask-robust + detector mask", "robust_silt", "normal_300")]
    base = {"csynth": f1("shadowed", "csynth")[0], "shadow_300": f1("raw", "shadow_300")[0], "normal_300": f1("raw", "normal_300")[0]}
    for st, lab, m, sp in spec:
        v = f1(m, sp)[0]
        dlt = "" if sp not in base or (m in ("raw", "shadowed")) else f"{v - base[sp]:+.2f}"
        data.append([st, lab, f(v, 2), dlt])
    table(s, MX, 1.4, SW - 2 * MX, data, [3.0, 5.3, 1.7, 1.73], 14, None, 0.385)

    # typical examples
    s = d.slide(False, notes="Fixed-percentile rule: test images at the 20th / 40th / 60th / 80th percentile of Ours (seed 0) inside-shadow PSNR. "
                "Columns: input with the shadow outlined, classical relighting, ShadowFormer, Ours, ground truth. Source: results/figures/typical.png.")
    backup_title(s, "Typical results (20th / 40th / 60th / 80th percentile)")
    tw = SW - 2 * MX
    pic(s, os.path.join(RES, "figures", "typical.png"), MX, 1.4, tw)

    # dataset regeneration
    s = d.slide(False, notes="The original dataset code was not available, so the dataset was rebuilt from the written specification with fixed seeds; "
                "counts differ slightly from the progress report. Source: data/splits/manifest.json.")
    backup_title(s, "Dataset regeneration")
    rr = man["removed_reasons"]
    data = [["", "Count"], ["Clear-day BDD100K val images", f"{man['n_source']:,}"],
            ["Removed: road < 1% of the image", rr.get("road<1%", 0)],
            ["Removed: no place for a tree shadow", rr.get("no_place:tree", 0)],
            ["Removed: no place for a pole shadow", rr.get("no_place:pole", 0)],
            ["Kept", f"{man['n_kept']:,}"], ["Train / val / test", f"{c['train']:,} / {c['val']} / {c['test']}"],
            ["Training crops (192 px)", f"{man['train_crops']:,}"],
            ["Shadow strength k (original test)", f"{man['k_range'][0]}–{man['k_range'][1]}"],
            ["Image size", f"{man['size'][0]} × {man['size'][1]}"]]
    table(s, MX, 1.5, 8.0, data, [5.5, 2.5], 16, None, 0.44)

    # runtime
    s = d.slide(False, notes="Batch 1, 640x360, median over 50 timed frames after warm-up (scripts/runtime.py). Shared GPU, so approximate. "
                "ShadowFormer parameter count is counted from its released weights file. Source: results/runtime.csv, results/train_runs.csv.")
    backup_title(s, "Runtime and size")
    names = {"B1": "Classical relighting", "B2": "Fourier amplitude swap", "B3": "ShadowFormer", "A1": "Spatial-only U-Net (A1)",
             "A2": "Ours (A2)", "A3": "Amplitude + phase (A3)"}
    prm = {"B3": N["params_B3"], "A1": N["params_A1"], "A2": N["params_ours"], "A3": N["params_A3"]}
    data = [["Method", "Device", "ms / frame", "FPS", "Parameters"]]
    hl = None
    for r in rows("runtime.csv"):
        data.append([names.get(r["method"], r["method"]), r["device"], f(float(r["ms"])), f(float(r["fps"])),
                     f"{prm[r['method']] / 1e6:.2f}M" if r["method"] in prm else "–"])
        if r["method"] == "A2":
            hl = len(data) - 1
    table(s, MX, 1.5, SW - 2 * MX, data, [3.6, 3.4, 1.6, 1.4, 1.73], 16, hl, 0.46)

    # sources
    s = d.slide(False, notes="References for questions.")
    backup_title(s, "Sources")
    src = ["NHTSA ODI, PE22002 closing report: " + NHTSA_URL,
           "BDD100K: Yu et al., CVPR 2020 (clear-day validation images, drivable-area labels)",
           "CULane: Pan et al., AAAI 2018 (official test lists, shadow and normal categories)",
           "YOLOP: Wu et al., Machine Intelligence Research 2022 (End-to-end weights)",
           "UFLDv2: Qin et al., TPAMI 2022 (CULane ResNet-34 weights)",
           "ShadowFormer: Guo et al., AAAI 2023 (ISTD+ weights)",
           "SILT shadow detector: Yang et al., ICCV 2023 (pretrained weights)"]
    text(s, MX, 1.5, SW - 2 * MX, 5.2, src, 18, INK, spacing=10)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no_pdf", action="store_true")
    ap.add_argument("--png", default=None)
    a = ap.parse_args()
    N = numbers()
    d = build(N)
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, "OSR_story.pptx")
    d.prs.save(out)
    print("slides", len(d.prs.slides), "size MB", round(os.path.getsize(out) / 1e6, 1))
    if a.no_pdf:
        return
    env = dict(os.environ, HOME=os.path.join(ROOT, "runs", "lo_home"))
    os.makedirs(env["HOME"], exist_ok=True)
    subprocess.run([SOFFICE, "--headless", "--convert-to", "pdf", "--outdir", OUT, out], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=900, env=env)
    pdf = os.path.join(OUT, "OSR_story.pdf")
    print("pdf MB", round(os.path.getsize(pdf) / 1e6, 1))
    if a.png:
        import fitz
        os.makedirs(a.png, exist_ok=True)
        for fn in os.listdir(a.png):
            os.remove(os.path.join(a.png, fn))
        doc = fitz.open(pdf)
        for i, pg in enumerate(doc):
            pg.get_pixmap(dpi=110).save(os.path.join(a.png, f"s{i + 1:02d}.png"))
        print("pages", len(doc))


if __name__ == "__main__":
    main()
