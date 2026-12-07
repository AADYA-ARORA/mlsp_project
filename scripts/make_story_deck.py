"""Story deck, graduate version: results/slides/OSR_story.pptx + OSR_story.pdf (16:9, 25 main slides + backup).

Every number on the slides and in the notes is read here from results/*.csv / *.json, the training configs and the
code constants (osr/model.py, osr/losses.py, osr/train.py, eval/bootstrap.py), or counted from a weights file.
Figures come from scripts/story_mascot.py, scripts/story_figures.py, scripts/story_figures2.py and scripts/story_demo.py.

Usage: python scripts/make_story_deck.py [--no_pdf] [--png DIR]
"""
import argparse
import csv
import inspect
import json
import os
import re
import subprocess
import sys
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures", "final")
OUT = os.path.join(RES, "slides")
CACHE = os.path.join(ROOT, "runs", "slide_cache_story")
SOFFICE = "/mnt/store/aarora24/mlsp_shadow/lo/opt/libreoffice26.2/program/soffice"
FONT = "Calibri"
SW, SH = 13.333, 7.5
MX = 0.8                      # left/right margin (in)
CW = SW - 2 * MX              # content width
INK, BLUE, AMBER = "171A1E", "2B7BD6", "F2B705"
GREY, MUTED, LIGHT, WHITE, BG, BAND = "6B7280", "A3A9B1", "D5D9DE", "FFFFFF", "F7F8FA", "F1F3F5"
AMBER_TXT = "B58800"          # amber dark enough for text on white
OURS = "A2conv"
MD_VARIANTS = {}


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


def half_up(x, d=1):
    """Round the 2-decimal value half-up (4.745 -> 4.75 -> 4.8), as agreed for the phantom rate."""
    two = Decimal(f"{x:.2f}")
    return str(two.quantize(Decimal(1).scaleb(-d), ROUND_HALF_UP))


def numbers():
    import yaml
    from osr import losses as LS
    from osr import model as MD
    from osr import train as TR
    from eval import bootstrap as BS
    N = {}
    N["lane_normal"], N["lane_shadow"] = f1("raw", "normal_full")[0], f1("raw", "shadow_full")[0]
    cul = {(r["method"], r["split"]): r for r in rows("culane_f1.csv")}
    N["n_shadow_full"], N["n_normal_full"] = int(cul[("raw", "shadow_full")]["n_images"]), int(cul[("raw", "normal_full")]["n_images"])
    for k, m in (("clean", "original"), ("in", "shadowed"), ("B1", "B1"), ("B3", "B3"), ("ours", OURS)):
        for sp, tag in (("synth_test_hard", "hard"), ("synth_test", "test")):
            for fld in ("phantom_per100", "drivable_miou", "map50", "missed_in_shadow_rate"):
                r = yolop(m, sp, fld)
                N[f"y_{k}_{tag}_{fld}"] = r[0] * (1 if fld == "phantom_per100" else 100)
                N[f"y_{k}_{tag}_n"] = r[1]
    N["ph_in_hard"], N["ph_ours_hard"] = N["y_in_hard_phantom_per100"], N["y_ours_hard_phantom_per100"]
    N["ph_clean_hard"] = N["y_clean_hard_phantom_per100"]
    N["ph_ours_hard_s"] = half_up(N["ph_ours_hard"])
    N["miou_in_hard"], N["miou_ours_hard"] = N["y_in_hard_drivable_miou"], N["y_ours_hard_drivable_miou"]
    N["lane_csyn_clean"], N["lane_csyn_in"], N["lane_csyn_ours"] = f1("raw", "csynth")[0], f1("shadowed", "csynth")[0], f1("csyn_" + OURS, "csynth")[0]
    N["lane_real_raw"], N["lane_real_ours"] = f1("raw", "shadow_300")[0], f1(OURS, "shadow_300")[0]
    N["lane_realn_raw"], N["lane_realn_ours"] = f1("raw", "normal_300")[0], f1(OURS, "normal_300")[0]
    N["lane_real_robust"] = f1("robust_silt", "shadow_300")[0]
    N["n_lane_ours_seeds"] = f1(OURS, "shadow_300")[1]
    orc = rows("oracle_windows.csv")
    N["amp8"], N["ph8"], N["shadowed_val"] = float(orc[0]["amp_in"]), float(orc[0]["phase_in"]), float(orc[0]["shadowed_in"])
    N["amp32"], N["ph32"] = [(float(r["amp_in"]), float(r["phase_in"])) for r in orc if r["window"] == "32"][0]
    N["ampg"], N["phg"] = float(orc[-1]["amp_in"]), float(orc[-1]["phase_in"])
    N["n_val"] = int(orc[0]["n_images"])
    for k, m in (("B0", "B0"), ("B1", "B1"), ("B2", "B2"), ("B3", "B3"), ("ours", OURS), ("A1", "A1conv"), ("A3", "A3conv"),
                 ("robust", "robust"), ("joint", "joint")):
        N["psnr_" + k] = iq(m)
        N["hard_" + k] = iq(m, "test_hard")
        N["est_" + k] = iq(m, mode="estimated")
    bs = {(r["a"], r["b"], r["metric"], r["split"]): r for r in rows("bootstrap.csv")}
    for b, k in (("B1", "B1"), ("B3", "B3"), ("A1conv", "A1"), ("A3conv", "A3")):
        r = bs[(OURS, b, "psnr_in", "test")]
        N["d_" + k] = (float(r["mean_diff"]), float(r["ci_lo"]), float(r["ci_hi"]), float(r["p_le_0"]))
        r = bs[(OURS, b, "psnr_in", "test_hard")]
        N["dh_" + k] = (float(r["mean_diff"]), float(r["ci_lo"]), float(r["ci_hi"]), float(r["p_le_0"]))
    N["bs"] = bs
    rt = {r["method"]: r for r in rows("runtime.csv")}
    N["rt"] = rt
    N["ms_ours"], N["fps_ours"] = float(rt["A2"]["ms"]), float(rt["A2"]["fps"])
    N["ms_B3"] = float(rt["B3"]["ms"])
    N["gpu"] = rt["A2"]["device"]
    N["rt_n"] = int(rt["A2"]["n"])
    tr = {r["name"]: r for r in rows("train_runs.csv")}
    N["tr"] = tr
    N["params_ours"], N["params_A1"], N["params_A3"] = (int(tr[f"{v}_lr4e-4_s0"]["params"]) for v in ("A2", "A1", "A3"))
    N["params_B3"] = shadowformer_params()
    N["params_large"] = int(tr["R2Lc_A2_20k_lr4e-4_s0"]["params"])
    man = json.load(open(os.path.join(ROOT, "data", "splits", "manifest.json")))
    N["man"] = man
    ok = lambda f: sum(1 for l in open(os.path.join(ROOT, "data", "splits", f)) if '"ok": true' in l)
    N["crops_v1"], N["crops_v2"] = ok("render_train.jsonl"), ok("render_train_v2.jsonl")
    hk = re.search(r"HARD_K = \(([\d.]+), ([\d.]+)\)", open(os.path.join(ROOT, "data", "build_hard.py")).read())
    N["hard_k"] = (hk.group(1), hk.group(2))
    sel = json.load(open(os.path.join(RES, "final_selection.json")))
    N["sel"] = sel
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", sel["runs"][OURS] + "_s0.yaml")))
    N["cfg"] = dict(TR.DEFAULTS, **cfg)
    N["amp_bound"] = MD.AMP_BOUND
    MD_VARIANTS.update(MD.VARIANTS)
    N["w_amp"], N["w_phase"], N["w_ssim"] = LS.W_AMP, LS.W_PHASE, LS.W_SSIM
    N["n_boot"] = inspect.signature(BS.paired_bootstrap).parameters["n_resamples"].default
    # validation story (A2, val PSNR inside shadow)
    vm = lambda names: (mean([float(tr[n]["val_psnr_in"]) for n in names]), len(names))
    N["val_48k"] = vm([f"A2_lr4e-4_s{i}" for i in range(3)])
    N["val_50k"] = vm(["R1_A2_50k_lr4e-4_s0"])
    N["val_clip"] = vm([f"R2clip_A2_50k_lr4e-4_s{i}" for i in range(3)])
    N["val_v12"] = vm([f"R2v12c_A2_50k_lr4e-4_s{i}" for i in range(3)])
    N["dead_large"] = float(tr["R2Lc_A2_20k_lr4e-4_s0"]["val_psnr_in"]) - float(tr["R2clip_A2_20k_lr4e-4_s0"]["val_psnr_in"])
    N["dead_gain"] = float(tr["R2gain_A2_20k_lr4e-4_s0"]["val_psnr_in"]) - float(tr["R1_A2_20k_lr4e-4_s0"]["val_psnr_in"])
    N["dead_phase"] = sel["val_means"]["A3"] - sel["val_means"]["A2"]
    N["fig2"] = json.load(open(os.path.join(FIG, "figures2_info.json")))
    N["real_picks"] = json.load(open(os.path.join(FIG, "real_picks.json")))
    return N


def shadowformer_params():
    import torch
    sd = torch.load(os.path.join(ROOT, "weights", "shadowformer_istdplus.pth"), map_location="cpu", weights_only=False)
    sd = sd.get("state_dict", sd)
    return int(sum(v.numel() for k, v in sd.items() if hasattr(v, "numel") and "relative_position_index" not in k and "attn_mask" not in k))


def f(x, d=1):
    return f"{x:.{d}f}"


def pm(t, d=2):
    """mean ± std (if more than one seed)."""
    if t is None:
        return "–"
    return f"{t[0]:.{d}f} ± {t[1]:.{d}f}" if t[1] is not None else f"{t[0]:.{d}f}"


def mparams(n):
    return f"{n / 1e6:.2f}M"


def sgn(x, d=2):
    return f"{x:+.{d}f}".replace("-", "−")


# ------------------------------------------------------------------ drawing helpers
def rgb(h):
    return RGBColor.from_string(h)


class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(SW), Inches(SH)
        self.blank = self.prs.slide_layouts[6]

    def slide(self, notes="", bg=WHITE):
        s = self.prs.slides.add_slide(self.blank)
        s.background.fill.solid()
        s.background.fill.fore_color.rgb = rgb(bg)
        if notes:
            s.notes_slide.notes_text_frame.text = notes if isinstance(notes, str) else "\n".join(notes)
        return s


def text(s, x, y, w, h, runs, size=24, color=INK, bold=False, anchor="top", spacing=None, align="left", italic=False):
    """runs: str, or list of paragraphs; a paragraph is a str or a list of (text, {size, color, bold, italic}) runs."""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.auto_size = None
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, 0)
    tf.vertical_anchor = {"top": MSO_ANCHOR.TOP, "middle": MSO_ANCHOR.MIDDLE, "bottom": MSO_ANCHOR.BOTTOM}[anchor]
    paras = runs if isinstance(runs, list) else [runs]
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = {"left": PP_ALIGN.LEFT, "right": PP_ALIGN.RIGHT, "center": PP_ALIGN.CENTER}[align]
        if spacing:
            para.space_before = Pt(spacing) if i else Pt(0)
        for t, o in (p if isinstance(p, list) else [(p, {})]):
            r = para.add_run()
            r.text = t
            fo = r.font
            fo.name = FONT
            fo.size = Pt(o.get("size", size))
            fo.bold = o.get("bold", bold)
            fo.italic = o.get("italic", italic)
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


def pic(s, path, x, y, w=None, h=None, crop=None, keep_png=False):
    p = path if keep_png or path.endswith(".jpg") else jpg(path)
    kw = {}
    if w is not None:
        kw["width"] = Inches(w)
    if h is not None:
        kw["height"] = Inches(h)
    sh = s.shapes.add_picture(p, Inches(x), Inches(y), **kw)
    if crop:
        sh.crop_left, sh.crop_right, sh.crop_top, sh.crop_bottom = crop
    return sh


def fill_crop(s, path, x, y, w, h, cx=0.5, cy=0.5, keep_png=False):
    im = Image.open(path)
    ia, ba = im.width / im.height, w / h
    l = r = t = b = 0.0
    if ia > ba:
        keep = ba / ia
        l = min(max(cx - keep / 2, 0), 1 - keep)
        r = 1 - keep - l
    else:
        keep = ia / ba
        t = min(max(cy - keep / 2, 0), 1 - keep)
        b = 1 - keep - t
    return pic(s, path, x, y, w, h, crop=(l, r, t, b), keep_png=keep_png)


def aspect(path):
    im = Image.open(path)
    return im.width / im.height


def rect(s, x, y, w, h, color, shape=MSO_SHAPE.RECTANGLE, radius=None):
    sh = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = rgb(color)
    sh.line.fill.background()
    sh.shadow.inherit = False
    if radius is not None and shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        sh.adjustments[0] = radius
    return sh


def arrow(s, x1, y, x2, color=MUTED, width=2.5):
    from pptx.enum.shapes import MSO_CONNECTOR
    from pptx.oxml.ns import qn
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y), Inches(x2), Inches(y))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(width)
    ln = c.line._get_or_add_ln()
    ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))
    return c


GROUP = "__group__"


def table(s, x, y, col_w, header, body, size=15, row_h=0.4, best=(), ours_rows=(), muted_rows=(), align=None, head_size=None):
    """Designed table: grey header with one hairline under it, light grey group bands, no other rules; best cells bold blue.
    body rows: list of cells, or (GROUP, label). best: set of (body_row, col). align: list of 'l'/'r' per column."""
    from pptx.oxml.ns import qn
    data = [header] + body
    nr, nc = len(data), len(header)
    gt = s.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(sum(col_w)), Inches(row_h * nr))
    t = gt.table
    tblPr = t._tbl.tblPr
    for attr in ("firstRow", "bandRow"):
        tblPr.set(attr, "0")
    sid = tblPr.find(qn("a:tableStyleId"))
    if sid is not None:
        sid.text = "{5940675A-B579-460E-94D1-54222C63F5DA}"
    for j, cw in enumerate(col_w):
        t.columns[j].width = Inches(cw)
    if align is None:
        align = ["l"] + ["r"] * (nc - 1)

    def border(c, bottom=None):
        tcPr = c._tc.get_or_add_tcPr()
        for side in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
            col = bottom if side == "a:lnB" else None
            ln = tcPr.makeelement(qn(side), {"w": "9525" if col else "0"})
            if col:
                sf = ln.makeelement(qn("a:solidFill"), {})
                sf.append(sf.makeelement(qn("a:srgbClr"), {"val": col}))
                ln.append(sf)
            else:
                ln.append(ln.makeelement(qn("a:noFill"), {}))
            tcPr.append(ln)

    for i in range(nr):
        t.rows[i].height = Inches(row_h)
        is_group = i > 0 and isinstance(data[i], tuple) and data[i][0] == GROUP
        if is_group:
            c0 = t.cell(i, 0)
            c0.merge(t.cell(i, nc - 1))
        for j in range(nc):
            c = t.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.08)
            c.margin_top = c.margin_bottom = Inches(0.02)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            if is_group:
                c.fill.solid()
                c.fill.fore_color.rgb = rgb(BAND)
            else:
                c.fill.background()
            border(c, MUTED if i == 0 else (LIGHT if i == nr - 1 else None))
            if is_group and j > 0:
                continue
            tf = c.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            if is_group:
                val, a_ = data[i][1], "l"
            else:
                val, a_ = data[i][j], align[j]
            p.alignment = PP_ALIGN.RIGHT if a_ == "r" else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = str(val)
            fo = r.font
            fo.name = FONT
            fo.size = Pt(head_size or size) if i == 0 else Pt(size)
            b = i - 1
            hl = (b, j) in best
            ours = b in ours_rows and j == 0
            fo.bold = i == 0 or is_group or hl or ours
            fo.color.rgb = rgb(GREY if (i == 0 or is_group or b in muted_rows) else (BLUE if (hl or ours) else INK))
    return gt


def best_cells(body, cols, mode, skip=()):
    """(row, col) of the best numeric value per column among body rows (mode per column: 'max' / 'min')."""
    out = set()
    for j, md in zip(cols, mode):
        vals = []
        for i, r in enumerate(body):
            if isinstance(r, tuple) or i in skip:
                continue
            m = re.match(r"^[−-]?[0-9.]+", str(r[j]).replace("−", "-"))
            if m:
                vals.append((float(m.group(0).replace("−", "-")), i))
        if vals:
            v = (max if md == "max" else min)(vals)[0]
            out |= {(i, j) for x, i in vals if x == v}
    return out


def title(s, t, size=36, y=0.55, color=INK):
    text(s, MX, y, CW, 0.8, t, size, color, True)


def kicker(s, t, y=0.6):
    text(s, MX, y, CW, 0.4, t, 18, GREY)


# ------------------------------------------------------------------ slides
NHTSA_URL = "https://static.nhtsa.gov/odi/inv/2022/INCLA-PE22002-25796.pdf"


def build(N):
    d = Deck()
    man, cfg = N["man"], N["cfg"]
    P = N["psnr_ours"]
    c = man["counts"]
    f2 = N["fig2"]
    ph_s = N["ph_ours_hard_s"]

    # 1 ------------------------------------------------------------- intro
    s = d.slide([
        "Opening: a self-driving car is the running character; the talk follows it from scared to fixed.",
        "Project: Fourier-domain shadow removal for driving scenes (MLSP course project).",
        "Four parts: the problem, the idea, the evidence, back to the car.",
        "Car illustrations are original artwork drawn for this deck."], bg=BG)
    pic(s, os.path.join(FIG, "car_happy_intro.png"), 0, 0, SW, SH, keep_png=True)
    text(s, MX, 0.75, 8.2, 0.95, "Meet our self-driving car.", 54, INK, True)
    text(s, MX, 1.75, 8.2, 0.45, "Fourier-Domain Shadow Removal for Driving Scenes", 24, GREY)
    text(s, MX, 2.25, 8.2, 0.4, "Aadya Arora · Susim Roy · Suchir Kohli · Guoshan Wang", 18, MUTED)

    # 2 ------------------------------------------------------------- scared
    s = d.slide([
        "A shadow is a dark shape with a sharp edge; the detector reads it as an obstacle and the car brakes for nothing."], bg=BG)
    pic(s, os.path.join(FIG, "car_scared.png"), 0, 0, SW, SH, keep_png=True)
    text(s, MX, 0.75, 6.4, 0.95, "It brakes for shadows.", 54, INK, True)

    # 3 ------------------------------------------------------------- NHTSA
    s = d.slide([
        "Source: NHTSA Office of Defects Investigation, PE22002 closing report: " + NHTSA_URL,
        "About 695,000 vehicles were covered by the investigation.",
        "Owner complaints: sudden braking with no vehicle ahead, speed dropping 10-20 mph within 1-3 s; "
        "conditions described included sunny days with shadows on the roadway.",
        "Careful wording: NHTSA reports what the complaints describe; shadows are not a proven cause.",
        "Why it matters here: shadows are a known real-world trigger for perception errors."])
    text(s, MX, 1.75, 6.2, 0.4, "What drivers reported to NHTSA", 22, GREY)
    text(s, MX, 2.3, 6.1, 3.6, [[("“", {"color": AMBER}), ("sunny conditions with shadows on the roadway", {}), ("”", {"color": AMBER})]],
         54, INK, True)
    facts = [([("695,000", {})], 80, "vehicles investigated"), ([("10–20", {}), (" mph", {"size": 40})], 80, "speed lost in 1–3 s"),
             ([("No vehicle ahead", {})], 44, "what the drivers saw")]
    y = 0.8
    for big, sz, small in facts:
        text(s, 7.75, y + (0.32 if sz == 44 else 0), 5.0, 1.2, [big], sz, INK, True)
        text(s, 7.8, y + 1.22, 4.9, 0.45, small, 22, GREY)
        y += 2.1

    # 4 ------------------------------------------------------------- what the car sees
    ph = f2["phantom_panels"]
    s = d.slide([
        f"One dark-shadow test image ({ph['stem']}): YOLOP reports a vehicle (red box, {ph['box'][2] - ph['box'][0]}×{ph['box'][3] - ph['box'][1]} px "
        f"at 640×360) at the far end of the shadow, against the tree line. No vehicle is there. Circle: 2.5× zoom.",
        f"Across the dark-shadow test set (288 images, shadow strength k {N['hard_k'][0]}–{N['hard_k'][1]}): "
        f"{f(N['ph_in_hard'])} phantoms per 100 images on the shadowed input; clean images {f(N['ph_clean_hard'])}.",
        "Phantom = YOLOP vehicle box (confidence ≥ 0.25) with more than half of it inside the shadow and IoU < 0.3 with every real vehicle.",
        f"Honest caveat: phantoms in our test are small, far-away boxes (this one {f2['phantom_panels']['box_area_pct']}% of the image); none is a large box on the road.",
        "Synthetic shadows on real BDD100K photos: we know the shadow-free truth, so every error can be measured. "
        "Boxes under 20 px are hidden for readability (the phantom is kept)."])
    fill_crop(s, os.path.join(FIG, "phantom_in.png"), 0, 0, 9.75, SH, cx=0.0)
    text(s, 10.2, 0.85, 2.9, 1.6, ["What the", "car sees."], 40, INK, True)
    text(s, 10.2, 2.75, 2.9, 1.6, f(N["ph_in_hard"]), 100, AMBER_TXT, True)
    text(s, 10.25, 4.4, 2.75, 2.2, ["fake obstacles per 100 images under dark shadows",
                                     [("YOLOP, 288 synthetic test images", {"size": 18, "color": MUTED})]], 22, GREY, spacing=6)

    # 5 ------------------------------------------------------------- real roads
    s = d.slide([
        "Four real frames from the CULane shadow category (tree avenue, overpass, underpass, van under trees); dash-cam logo, clock and hood cropped out.",
        f"Same lane detector (UFLDv2, ResNet-34, CULane weights): F1 {f(N['lane_normal'])} on the official normal split "
        f"({N['n_normal_full']:,} frames) vs {f(N['lane_shadow'])} on the shadow split ({N['n_shadow_full']} frames).",
        "Caveat: shadow-split frames are also harder scenes in other ways; shadows are what defines that split."])
    text(s, MX, 0.55, CW, 0.8, [[("Lanes found: ", {}), (f(N["lane_normal"]), {}), (" → ", {}), (f(N["lane_shadow"]), {"color": AMBER_TXT}),
                                 (" F1 in shadow.", {})]], 36, INK, True)
    text(s, MX, 1.2, CW, 0.4, f"UFLDv2 on CULane: normal split ({N['n_normal_full']:,} frames) vs shadow split ({N['n_shadow_full']} frames)", 18, GREY)
    gw = (CW - 0.12) / 2
    gh = gw / 2.4
    for i in range(4):
        pic(s, os.path.join(FIG, f"roads_{i + 1}.jpg"), MX + (i % 2) * (gw + 0.12), 1.85 + (i // 2) * (gh + 0.12), gw, gh)

    # 6 ------------------------------------------------------------- what is a shadow
    s = d.slide([
        f"Sunlight is blocked and only skylight is left, so each pixel in the shadow is dimmed by k ({man['k_range'][0]}–{man['k_range'][1]} in our test, "
        f"{N['hard_k'][0]}–{N['hard_k'][1]} on the dark test); inside a small window that is a multiplication, which is the next slide."], bg=BG)
    text(s, MX, 0.75, 7.6, 1.8, ["What is a shadow,", "really?"], 54, INK, True)
    text(s, MX, 2.85, 7.2, 0.9, [[("I′ = I · (1 − M (1 − k))", {})]], 40, BLUE, True)
    text(s, MX, 3.75, 6.6, 0.6, "M = shadow map, k = light that is left.", 22, GREY)
    cw_ = 6.4
    pic(s, os.path.join(FIG, "car_thinking.png"), SW - cw_ - 0.3, SH - cw_ * 9 / 16 - 0.1, cw_, keep_png=True)

    # 7 ------------------------------------------------------------- why Fourier
    wf = f2["why_fourier2"]
    s = d.slide([
        f"Left: one 32×32 road window fully inside a shadow (rule in selection.md). Fourier transform splits it into amplitude (how strong each "
        f"pattern is) and phase (where patterns are). On its 12 strongest frequencies the shadow scales the amplitude "
        f"(median ratio to clean {wf['median_amp_ratio']['Shadowed']:.2f}) and leaves the phase (mean change {wf['mean_abs_phase_diff']['Shadowed']:.3f} rad); "
        f"our output restores the amplitude (ratio {wf['median_amp_ratio']['Ours']:.2f}).",
        f"Right, oracle on {N['n_val']} validation images: replace only the amplitude (or only the phase) of each window with the clean one. "
        f"8-px windows: amplitude-only {f(N['amp8'])} dB vs phase-only {f(N['ph8'])} dB; the shadowed input is {f(N['shadowed_val'])} dB.",
        f"The gap closes as windows grow (global: {f(N['ampg'])} vs {f(N['phg'])} dB): globally a shadow is not a pure amplitude change, hence local windows.",
        "PSNR inside shadow = computed only over pixels with mask ≥ 0.5."])
    title(s, "Locally, a shadow is just an amplitude change.")
    pic(s, os.path.join(FIG, "why_fourier2.png"), MX, 1.55, 7.1)
    pic(s, os.path.join(FIG, "oracle2.png"), MX + 7.1 + 0.13, 1.55, 4.5)

    # 8 ------------------------------------------------------------- what models miss + why a U-Net
    s = d.slide([
        "CNNs: each layer sees a small neighbourhood; seeing a whole large shadow takes many layers.",
        f"Transformers such as ShadowFormer see globally, but are heavy ({mparams(N['params_B3'])} parameters, {f(N['ms_B3'], 0)} ms per 640×360 frame on our "
        f"{N['gpu']}) and know nothing about how shadows form.",
        f"Ours: a Fourier layer mixes every pixel of a {cfg['win']}×{cfg['win']} window in one step, and what it edits (the amplitude) is exactly what a shadow changes.",
        "U-Net: deeper levels see coarser scales, so the same block handles small and big shadows; skips keep detail; "
        "the output is input + predicted correction (residual), so unshadowed pixels are easy to leave alone.",
        f"Ours: {N['params_ours']:,} parameters, {f(N['ms_ours'])} ms per frame."])
    title(s, "What modern models miss.")
    body = [["CNN", "a small neighbourhood per layer", "none", "–"],
            ["Transformer (ShadowFormer)", "the whole image (attention)", "none", f"{mparams(N['params_B3'])} · {f(N['ms_B3'], 0)} ms"],
            ["Ours", f"a whole {cfg['win']}×{cfg['win']} window per layer, at 4 scales", "shadow = amplitude scaling", f"{mparams(N['params_ours'])} · {f(N['ms_ours'], 0)} ms"]]
    table(s, MX, 1.5, [3.3, 4.0, 2.55, 1.88], ["Model", "Sees in one layer", "Physical prior", "Size · time / frame"], body, 16, 0.5,
          best={(2, 1), (2, 2), (2, 3)}, ours_rows={2}, align=["l", "l", "l", "r"])
    text(s, MX, 3.75, 4.6, 2.8, ["Why a U-Net?", [("Coarse levels see big shadows, fine levels small ones.", {"bold": False, "size": 20, "color": GREY})],
                                 [("It predicts only the correction.", {"bold": False, "size": 20, "color": GREY})]], 28, INK, True, spacing=8)
    pic(s, os.path.join(FIG, "unet_small.png"), SW - MX - 6.6, 3.85, 6.6)

    # 9 ------------------------------------------------------------- architecture (overview; figure from results/figures/osr_architecture.drawio)
    s = d.slide([
        f"Input: shadowed image + shadow map. Widths {'/'.join(map(str, MD_VARIANTS['A2'][1]))} (Ours, A2); A1 and A3 use slightly different widths "
        "so that all three have similar parameter counts. Stride-2 convolutions down, bilinear up, skip connections; every block gets the resized shadow map.",
        "The output is the input plus a predicted correction (global residual), so pixels outside the shadow are easy to leave alone.",
        f"Parameters: Ours {N['params_ours']:,}; same-size ablations: spatial-only A1 {N['params_A1']:,}, amplitude + phase A3 {N['params_A3']:,}.",
        "Every method gets the same shadow map."])
    title(s, "Our model: a small U-Net with Fourier blocks.")
    ow = CW
    oh = ow * 770 / 1840
    pic(s, os.path.join(FIG, "arch_overview.png"), MX, 1.55, ow, keep_png=True)

    # 9b ------------------------------------------------------------ inside one block
    s = d.slide([
        f"Every block: a spatial branch (3×3 conv, GELU, 3×3 conv) and a frequency branch: split into {cfg['win']}×{cfg['win']} windows, rFFT2; "
        f"a 1×1-conv network f_A reads log(1+|F|) and the window's mean shadow-map value and predicts a log-amplitude scale a, bounded to ±{N['amp_bound']:g} by tanh; "
        "F is multiplied by exp(a) (amplitude scaled, phase kept), inverse FFT, windows merged. f_A's last layer is zero-initialised (identity at the start). "
        "Branches concatenated, GELU, 1×1 conv, residual.",
        "Ablations: A1 has no frequency branch; A3 also edits the phase, exp(i·π/4·tanh g_P). Ours is A2, amplitude only, as the oracle suggested.",
        f"Loss = L1 + {N['w_amp']} · amplitude L1 + {N['w_phase']} · phase term (1 − cos Δφ) + {N['w_ssim']} · (1 − SSIM). The Fourier terms are kept an order "
        "of magnitude below the pixel loss as spectral regularisers; phase gets the smallest weight because it is noisy at low-energy frequencies and barely changed by shadows."])
    title(s, "Inside every block: the Fourier–Spatial Block.")
    bh = 4.5
    bw = bh * 1840 / 700
    pic(s, os.path.join(FIG, "arch_block.png"), MX + (CW - bw) / 2, 1.45, bw, keep_png=True)
    text(s, MX, 6.25, CW, 0.5, [[("Loss  ", {"color": GREY, "bold": True}),
                                 (f"L1 + {N['w_amp']}·amplitude L1 + {N['w_phase']}·phase + {N['w_ssim']}·(1 − SSIM)", {})]], 22, INK)

    # 10 ------------------------------------------------------------ setup
    s = d.slide([
        f"BDD100K validation photos taken on clear days: {man['n_source']:,}; {man['n_removed']} removed (too little road or no room for a shadow) "
        f"-> {man['n_kept']:,}; fixed split {c['train']:,} / {c['val']} / {c['test']}.",
        f"Training crops {man['crop']}×{man['crop']}: {N['crops_v1']:,} from the main shadow renderer and {N['crops_v2']:,} from a second, more realistic one "
        "(soft penumbra, darker range, shadows over cars and lane marks); validation and test use the main renderer only.",
        f"Optimiser AdamW, lr {cfg['lr']:g}, weight decay {cfg['weight_decay']:g}, batch {cfg['batch']}, {cfg['iters']:,} iterations, "
        f"gradient clipping {cfg['clip']:g}, {cfg['warmup']:,}-iteration linear warm-up.",
        f"Learned models: 3 seeds, mean ± std. Model chosen on validation only; test run once after the choice was frozen.",
        f"Significance: paired bootstrap over test images, {N['n_boot']:,} resamples, per-image scores averaged over seeds first."])
    title(s, "Setup.")
    cells = [(f"{man['n_source']:,}→{man['n_kept']:,}", "BDD100K clear-day photos, after filtering"),
             (f"{c['train']:,}/{c['val']}/{c['test']}", "train / val / test images"),
             (f"{N['crops_v1'] + N['crops_v2']:,}", f"training crops, {man['crop']}×{man['crop']} (two renderers)"),
             (f"{len(man['types'])}", "shadow types: tree, pole, vehicle"),
             (f"{cfg['iters'] // 1000}k", f"AdamW iterations, lr {cfg['lr']:g}"),
             (f"{cfg['clip']:g} · {cfg['warmup'] // 1000}k", "gradient clip · warm-up iterations"),
             ("3", "seeds per learned model"),
             (f"{N['n_boot']:,}", "paired bootstrap resamples")]
    colx = [MX, MX + 3.0, MX + 6.0, MX + 9.0]
    for i, (big, small) in enumerate(cells):
        x, y = colx[i % 4], 1.7 + (i // 4) * 2.15
        text(s, x, y, 2.95, 0.85, big, 30 if len(big) > 8 else 44, BLUE if i in (2, 4) else INK, True)
        text(s, x + 0.02, y + 0.9, 2.7, 0.8, small, 18, GREY)
    text(s, MX, 6.15, CW, 0.5, "Model chosen on validation only; test touched once.", 24, INK, True)

    # 11 ------------------------------------------------------------ contenders
    rt = N["rt"]
    msf = lambda k: f"{float(rt[k]['ms']):.1f}" + (" (CPU)" if "CPU" in rt[k]["device"] else "")
    s = d.slide([
        "B0 no removal: the input itself (lower bound).",
        "B1 classical relighting: per-channel gain that matches the shadowed road to the road just outside the shadow (ring around the mask).",
        "B2 Fourier swap (FDA-style): replace the low-frequency amplitude inside the shadow with that of the lit road.",
        "B3 ShadowFormer: pretrained state-of-the-art transformer (the authors' released weights, see Sources), not retrained on roads; same image and shadow map.",
        "A1 spatial-only U-Net: same size, no Fourier branch (does Fourier help?). A3 amplitude + phase (does editing phase help?).",
        f"A2 = Ours: amplitude only. Times: batch 1, 640×360, median of {N['rt_n']} frames; B1/B2 on one CPU process, others on {N['gpu']}."])
    title(s, "The contenders.")
    body = [(GROUP, "Baselines"),
            ["B0  No removal", "lower bound", "–", "–"],
            ["B1  Classical relighting", "per-channel gain matched to the nearby lit road", "–", msf("B1")],
            ["B2  Fourier swap (FDA-style)", "replace the low-frequency amplitude", "–", msf("B2")],
            ["B3  ShadowFormer", "pretrained state-of-the-art transformer", mparams(N["params_B3"]), msf("B3")],
            (GROUP, "Ablations (same size as Ours)"),
            ["A1  Spatial-only U-Net", "no Fourier branch: does Fourier help?", mparams(N["params_A1"]), msf("A1")],
            ["A3  Amplitude + phase", "also edits phase: does phase help?", mparams(N["params_A3"]), msf("A3")],
            (GROUP, "Ours"),
            ["A2  Amplitude only", "edits only the Fourier amplitude", mparams(N["params_ours"]), msf("A2")]]
    table(s, MX, 1.35, [3.45, 5.55, 1.25, 1.48], ["Method", "What it tests", "Params", "ms / frame"], body, 16, 0.42, ours_rows={9},
          align=["l", "l", "r", "r"])
    text(s, MX, 6.55, CW, 0.5, "Every method gets the same shadow map.", 24, INK, True)

    # 13 ------------------------------------------------------------ visual results
    gz = f2["grid_zoom"]
    gw_ = 6.05 * aspect(os.path.join(FIG, "grid_zoom.png"))  # same width as before; full-image rows only
    gpath = os.path.join(FIG, "grid_main.png")
    gh_ = gw_ / aspect(gpath)
    s = d.slide([
        "Three test images (vehicle, pole, tree shadow). Columns: input, the shadow map every method receives, our output, the true shadow-free image.",
        "The white box marks the shadow region.",
        "Selection rule (written before looking at other methods): shadow > 4% of the image, one connected region with > 70% of the mask, "
        "our PSNR above the test median; then one per shadow type by eye (selection.md).",
        f"Test-set average for Ours: {pm(P)} dB inside the shadow (3 seeds); input {f(N['psnr_B0'][0], 2)} dB."])
    heads = ["Input", "Shadow map", "Ours", "Ground truth"]
    cwid = gw_ * 960 / (4 * 960 + 3 * 22)
    hy = max(0.55, (7.5 - (gh_ + 0.43)) / 2)   # centre the header row + grid vertically
    gy = hy + 0.43
    for j, h in enumerate(heads):
        text(s, MX + j * (cwid + gw_ * 22 / (4 * 960 + 3 * 22)), hy, cwid, 0.4, h, 18, BLUE if h == "Ours" else INK, True)
    pic(s, gpath, MX, gy, gw_)
    rx = MX + gw_ + 0.45
    text(s, rx, gy - 1.3, SW - MX - rx, 1.2, ["Ours ≈", "ground truth."], 32, INK, True)
    for i, g in enumerate(gz):
        c = gy + gh_ * (i * 576 + 270) / 1692   # centre of row i in grid_main.png (540-px rows, 36-px gaps)
        text(s, rx, c - 0.5, SW - MX - rx, 0.6, [[(f(g["psnr_in_input"]), {"color": MUTED}), (" → ", {"color": MUTED, "size": 22}),
                                                (f(g["psnr_in_ours"]), {"color": BLUE}), (" dB", {"size": 18, "color": GREY})]], 30, INK, True)
        text(s, rx, c, SW - MX - rx, 0.4, f"{g['type']} shadow · PSNR inside, input → Ours", 14, GREY)

    # 14 ------------------------------------------------------------ main results
    items = [("B0  No removal", "B0", None, "B0"), ("B1  Classical relighting", "B1", None, "B1"), ("B2  Fourier swap", "B2", None, "B2"),
             ("B3  ShadowFormer", "B3", N["params_B3"], "B3"), ("A1  Spatial-only U-Net", "A1conv", N["params_A1"], "A1"),
             ("A3  Amplitude + phase", "A3conv", N["params_A3"], "A3"), ("A2  Ours, amplitude only", OURS, N["params_ours"], "A2")]
    body = []
    for lab, m, prm, rk in items:
        if rk == "B0":
            body.append((GROUP, "Baselines"))
        if rk == "A1":
            body.append((GROUP, "Ablations"))
        if rk == "A2":
            body.append((GROUP, "Ours"))
        ms_ = "–" if rk == "B0" else f(float(rt[rk]["ms"]))
        body.append([lab, pm(iq(m)), pm(iq(m, field="psnr_out")), pm(iq(m, field="psnr_all")), pm(iq(m, field="ssim_in"), 4),
                     pm(iq(m, "test_hard")), "–" if prm is None else mparams(prm), ms_])
    best = best_cells(body, [1, 2, 3, 4, 5], ["max"] * 5)
    s = d.slide([
        f"Synthetic test, {c['test']} images, exact shadow maps. Learned models: mean ± std over 3 seeds; baselines are deterministic (one run).",
        "Inside / outside / whole = PSNR over shadow pixels (mask ≥ 0.5), the other pixels, and all pixels.",
        f"Dark shadows: the same test images re-rendered with k {N['hard_k'][0]}–{N['hard_k'][1]} (darker than the {man['k_range'][0]}–{man['k_range'][1]} of the main test).",
        "Bold blue = best in the column. Ours is best inside the shadow, on the whole image and on dark shadows; outside the shadow every learned "
        "model is near-perfect and A3 leads by a hundredth of a dB. A3 is within noise of Ours (next slide); A1 is faster (no FFT).",
        f"ms per 640×360 frame, batch 1; B1/B2 on one CPU process, learned models and ShadowFormer on {N['gpu']}."])
    title(s, "Main results.")
    hdr = ["Method", "PSNR in", "PSNR out", "PSNR all", "SSIM in", "Dark: PSNR in", "Params", "ms"]
    table(s, MX, 1.4, [2.6, 1.42, 1.42, 1.42, 1.62, 1.42, 0.93, 0.9], hdr, body, 14, 0.44, best=best,
          ours_rows={len(body) - 1}, head_size=15)
    text(s, MX, 6.42, CW, 0.4, [[("PSNR in / out / all", {"bold": True, "color": INK}),
                                 (" = over the shadow (mask ≥ 0.5), the rest, the whole image, in dB, higher is better  ·  ", {}),
                                 ("SSIM", {"bold": True, "color": INK}), (" 0–1, higher is better", {})]], 15, GREY)
    text(s, MX, 6.8, CW, 0.4, f"{c['test']} test images · mean ± std over 3 seeds for learned models · "
                               f"Dark = shadow strength k {N['hard_k'][0]}–{N['hard_k'][1]} · ms per 640×360 frame", 14, MUTED)

    # 15 ------------------------------------------------------------ significance
    dB1, dB3, dA1, dA3 = N["d_B1"], N["d_B3"], N["d_A1"], N["d_A3"]
    s = d.slide([
        f"Paired bootstrap on the {c['test']} test images, {N['n_boot']:,} resamples; per-image PSNR inside the shadow, learned models averaged over 3 seeds first.",
        f"Ours − B1 {sgn(dB1[0])} [{sgn(dB1[1])}, {sgn(dB1[2])}]; Ours − B3 {sgn(dB3[0])} [{sgn(dB3[1])}, {sgn(dB3[2])}].",
        f"Ours − A1 {sgn(dA1[0])} [{sgn(dA1[1])}, {sgn(dA1[2])}]: the Fourier branch helps at equal size.",
        f"Ours − A3 {sgn(dA3[0])} [{sgn(dA3[1])}, {sgn(dA3[2])}]: the interval includes 0 (fraction of resamples ≤ 0: {dA3[3]:.2f}). "
        "Editing phase does not help, as the oracle predicted; we keep the simpler model."])
    title(s, "Is the gain real?")
    text(s, MX, 1.2, CW, 0.4, f"Paired bootstrap, {c['test']} test images, {N['n_boot']:,} resamples, 95% confidence intervals", 18, GREY)
    pic(s, os.path.join(FIG, "forest.png"), MX + 0.06, 1.85, 11.6)
    text(s, MX, 6.0, CW, 0.6, "Fourier beats spatial; phase edits add nothing, as the oracle predicted.", 28, INK, True)

    # 16 ------------------------------------------------------------ journey / ablations
    vfmt = lambda t: f(t[0], 2)
    body = [(GROUP, "Kept"),
            ["4.8k iterations", N["val_48k"][1], vfmt(N["val_48k"]), ""],
            ["50k iterations", N["val_50k"][1], vfmt(N["val_50k"]), sgn(N["val_50k"][0] - N["val_48k"][0])],
            ["+ clipping, warm-up", N["val_clip"][1], vfmt(N["val_clip"]), sgn(N["val_clip"][0] - N["val_50k"][0])],
            ["+ realistic shadows", N["val_v12"][1], vfmt(N["val_v12"]), sgn(N["val_v12"][0] - N["val_clip"][0])],
            (GROUP, "Dropped"),
            ["Larger model", 1, "", sgn(N["dead_large"])],
            ["RGB-gain output head", 1, "", sgn(N["dead_gain"])],
            ["Phase edits (A3)", 3, "", sgn(N["dead_phase"])]]
    s = d.slide([
        "Left: test PSNR inside the shadow after each development step (mean of 3 seeds for learned models). The first four learned steps used the "
        "amplitude + phase model (A3); the last step switches to amplitude only. Test numbers are shown only to illustrate; every choice was "
        "made on validation (the table), and the test set was scored after the choice was frozen.",
        f"Right: the decisions, on validation ({N['n_val']} images), Ours (A2), val PSNR inside shadow in dB; n = seeds.",
        f"Most of the gain came from training long enough (4.8k -> 50k iterations); clipping + warm-up added a little; "
        f"realistic training shadows cut the seed spread (std {N['val_clip'][0] and np.std([float(N['tr'][f'R2clip_A2_50k_lr4e-4_s{i}']['val_psnr_in']) for i in range(3)], ddof=1):.2f} -> "
        f"{np.std([float(N['tr'][f'R2v12c_A2_50k_lr4e-4_s{i}']['val_psnr_in']) for i in range(3)], ddof=1):.2f} dB).",
        f"Dead ends at 20k iterations, 1 seed: larger model ({mparams(N['params_large'])}) {sgn(N['dead_large'])} dB; RGB-gain output head {sgn(N['dead_gain'])} dB. "
        f"Phase edits (A3 vs A2 at 50k, 3 seeds) {sgn(N['dead_phase'])} dB."])
    title(s, "What worked, and what didn't.")
    pic(s, os.path.join(FIG, "journey2.png"), MX, 1.5, 7.7)
    text(s, 8.85, 1.45, 3.9, 0.4, "Validation, Ours (A2), dB", 16, GREY, True)
    table(s, 8.85, 1.9, [1.95, 0.35, 0.85, 0.73], ["Step", "n", "Val", "Δ"], body, 14, 0.42, best={(4, 2)},
          muted_rows=set(), align=["l", "r", "r", "r"])

    # 16b ----------------------------------------------------------- what else we tested
    at = N["fig2"]["also_tested"]
    w = {k: v[0] for k, v in at["win"]}
    ov = {k: v[0] for k, v in at["overlap"]}
    sw = at["sweep"]
    s = d.slide([
        f"All four panels span the same 2 dB, so heights compare directly. Panels 1–3: A3 (amplitude + phase) at {at['iters']:,} iterations, "
        "PSNR inside the shadow on the synthetic test set; panels 1–2 mean ± std over 3 seeds.",
        f"Window size: 16 / 32 / 64 / global = {' / '.join(f(w[k], 2) for k in ('16', '32', '64', 'Global'))} dB; seed std "
        f"{min(v[1] for _, v in at['win']):.2f}–{max(v[1] for _, v in at['win']):.2f} dB, "
        "so local windows are all alike and global is slightly worse.",
        f"50%-overlap windows (sqrt-Hann): {f(ov['50%'], 2)} vs {f(ov['None'], 2)} dB without overlap: no gain, so we kept plain windows.",
        "Held-out shadow type (seed 0): a model trained without that type, scored on test images of that type: "
        + "; ".join(f"{t} {f(a, 2)} seen vs {f(h, 2)} held out" for t, a, h in at["heldout"])
        + ". Tree drops a little, pole and vehicle go up: no consistent drop on an unseen type.",
        f"Learning rate (validation, seed 0, {at['iters']:,} iterations): " + "; ".join(f"{v} " + " / ".join(f(x, 2) for x in ys) for v, ys in sw.items())
        + " dB at 1e-4 / 2e-4 / 4e-4. Highest rate was best for every variant, and 4e-4 is used everywhere.",
        f"Takeaway: window size, overlap and an unseen type move the score by at most "
        f"{max([abs(v[0] - w['32']) for _, v in at['win']] + [abs(ov['50%'] - ov['None'])] + [abs(h - a) for _, a, h in at['heldout']]):.2f} dB; "
        f"the learning rate moves it by up to {max(max(ys) - min(ys) for ys in sw.values()):.2f} dB, and training length far more (previous slide)."])
    title(s, "What else we tested.")
    pic(s, os.path.join(FIG, "also_tested.png"), MX, 1.35, 11.75)
    text(s, MX, 5.5, CW, 0.6, "Window details barely matter; training settings do.", 28, INK, True)
    text(s, MX, 6.15, CW, 0.8, [f"Window, overlap, unseen type: A3, {at['iters']:,} iterations, synthetic test, PSNR inside shadow; "
                                 "dots = mean of 3 seeds, bars = ± std (unseen type: seed 0)",
                                 "Learning rate: validation, seed 0, same iterations"], 14, MUTED, spacing=2)

    # 17 ------------------------------------------------------------ robustness
    em = f2["robustness2"][0]
    s = d.slide([
        "Left: the shadow map given to the model is degraded; the score is still measured on the true shadow. Eroded / dilated by 7 px, "
        "noisy (random blobs and holes), or estimated from the image by a simple brightness rule.",
        f"Ours relies on a good map: estimated mask {f(N['est_ours'][0])} dB (3 seeds). Training with perturbed maps (mask-robust, 1 seed) "
        f"lifts that to {f(N['est_robust'][0])} dB, at a cost on exact maps ({f(N['psnr_robust'][0])} vs {f(P[0])} dB).",
        f"Right: dark-shadow test (k {N['hard_k'][0]}–{N['hard_k'][1]}): Ours {pm(N['hard_ours'])} dB vs ShadowFormer {f(N['hard_B3'][0], 2)} and classical "
        f"{f(N['hard_B1'][0], 2)}; Ours − ShadowFormer there {sgn(N['dh_B3'][0])} dB, 95% CI [{sgn(N['dh_B3'][1])}, {sgn(N['dh_B3'][2])}] (bootstrap table in backup).",
        "Full table with 3/7/15-px erosion and dilation in backup."])
    title(s, "Robust to darker shadows, not to bad masks.")
    text(s, MX, 1.3, 7.4, 0.4, "Shadow-map quality, PSNR inside shadow (dB)", 18, INK, True)
    pic(s, os.path.join(FIG, "robust_masks.png"), MX, 1.75, 7.4)
    text(s, MX + 7.53, 1.3, 4.4, 0.4, f"Darker shadows (k {N['hard_k'][0]}–{N['hard_k'][1]}), dB", 18, INK, True)
    pic(s, os.path.join(FIG, "robust_dark.png"), MX + 7.53, 1.75, 4.4)
    text(s, MX, 6.45, CW, 0.5, [[("Estimated mask: ", {"color": GREY, "bold": False}), (f(N["est_ours"][0]), {"color": MUTED}), (" → ", {"color": MUTED}),
                                 (f(N["est_robust"][0]), {"color": BLUE}), (" dB with mask-robust training", {"color": GREY, "bold": False})]], 22, INK, True)

    # 18 ------------------------------------------------------------ driving tasks
    def yrow(lab, k):
        return [lab, f(N[f"y_{k}_hard_drivable_miou"], 1), f(N[f"y_{k}_hard_map50"], 1), f(N[f"y_{k}_hard_missed_in_shadow_rate"], 1),
                ph_s if k == "ours" else f(N[f"y_{k}_hard_phantom_per100"], 1)]
    yb = [yrow("Clean (reference)", "clean"), yrow("Shadowed", "in"), yrow("B1  Classical", "B1"), yrow("B3  ShadowFormer", "B3"), yrow("Ours", "ours")]
    ybest = best_cells(yb, [1, 2, 3, 4], ["max", "max", "min", "min"], skip={0})
    lb = [(GROUP, "Our shadows on CULane frames"),
          ["No shadow", f(N["lane_csyn_clean"], 2)], ["Shadowed", f(N["lane_csyn_in"], 2)], ["Ours", f(N["lane_csyn_ours"], 2)],
          (GROUP, "Real CULane frames (300 each)"),
          ["Shadow frames, raw", f(N["lane_real_raw"], 2)], ["Shadow frames, Ours", f(N["lane_real_ours"], 2)],
          ["Normal frames, raw", f(N["lane_realn_raw"], 2)], ["Normal frames, Ours", f(N["lane_realn_ours"], 2)]]
    lbest = {(3, 1), (5, 1), (8, 1)}
    s = d.slide([
        f"Left, YOLOP on the dark-shadow test ({c['test']} images); Ours = mean of 3 seeds ({f(N['ph_ours_hard'], 3)} phantoms per 100 images, shown as {ph_s}). "
        "Clean = the original photos, a reference, not a method.",
        f"Ours brings road mIoU back to the clean level ({f(N['miou_ours_hard'], 2)} vs {f(N['y_clean_hard_drivable_miou'], 2)}) and has the fewest phantoms; "
        "vehicle mAP barely moves for any method (shadows rarely hide whole cars here).",
        f"Right, lanes (UFLDv2 F1 %). Our shadows painted on 300 CULane normal frames, exact maps: {f(N['lane_csyn_in'], 2)} -> {f(N['lane_csyn_ours'], 2)} "
        f"(no shadow {f(N['lane_csyn_clean'], 2)}).",
        f"Real frames: no ground-truth shadow map, so a simple brightness rule estimates it; Ours (3 seeds) {f(N['lane_real_ours'], 2)} vs raw {f(N['lane_real_raw'], 2)} "
        f"on shadow frames, i.e. slightly worse; normal frames {f(N['lane_realn_raw'], 2)} -> {f(N['lane_realn_ours'], 2)}. "
        f"With the SILT detector and mask-robust training: {f(N['lane_real_robust'], 2)} (backup). The estimated shadow map is the limit."])
    title(s, "Does the car see better?")
    text(s, MX, 1.3, 6.6, 0.4, "YOLOP, dark-shadow test (%, phantoms per 100 images)", 18, INK, True)
    table(s, MX, 1.8, [2.1, 1.25, 1.05, 1.0, 1.2], ["Image", "Road mIoU", "Car mAP", "Missed", "Phantoms"], yb, 15, 0.52,
          best=ybest, ours_rows={4}, muted_rows={0})
    text(s, 8.0, 1.3, 4.73, 0.4, "Lanes, UFLDv2 F1 (%)", 18, INK, True)
    table(s, 8.0, 1.8, [3.45, 1.28], ["Frames", "F1"], lb, 15, 0.42, best=lbest, ours_rows=set())
    text(s, MX, 6.7, CW, 0.4, [[("Missed", {"bold": True, "color": INK}), (" = real car more than half in shadow, not detected  ·  ", {}),
                                 ("Phantom", {"bold": True, "color": INK}), (" = box more than half in shadow that matches no real car", {})]], 15, GREY)
    text(s, MX, 5.15, 6.6, 1.6, [[("Real frames: ", {"bold": True, "color": INK}),
                                  ("the shadow map is the limit. With a brightness-rule map, lane F1 drops slightly "
                                   f"({f(N['lane_real_raw'], 2)} → {f(N['lane_real_ours'], 2)}).", {"bold": False, "color": GREY})]], 20, INK)

    # 19 ------------------------------------------------------------ efficiency
    s = d.slide([
        f"Bubble position: parameters (log scale) vs PSNR inside the shadow on the test set; bubble area ∝ time per 640×360 frame on {N['gpu']}.",
        f"Ours {mparams(N['params_ours'])} parameters, {f(N['ms_ours'])} ms ({f(N['fps_ours'], 0)} FPS); ShadowFormer {mparams(N['params_B3'])}, {f(N['ms_B3'])} ms: "
        f"{N['params_B3'] / N['params_ours']:.1f}× fewer parameters, {N['ms_B3'] / N['ms_ours']:.1f}× faster.",
        f"+{dB3[0]:.1f} dB over ShadowFormer, 95% CI [{sgn(dB3[1])}, {sgn(dB3[2])}].",
        f"A1 (no FFT) is fastest but {dA1[0]:.1f} dB worse; A3 costs the same as Ours and is not better."])
    title(s, "Better, smaller, faster.")
    pic(s, os.path.join(FIG, "efficiency.png"), MX, 1.45, 7.8)
    rx = 9.2
    text(s, rx, 1.6, 3.6, 1.1, [[(f"+{dB3[0]:.1f}", {}), (" dB", {"size": 32})]], 66, BLUE, True)
    text(s, rx + 0.03, 2.65, 3.5, 0.5, "over ShadowFormer", 20, GREY)
    text(s, rx, 3.45, 3.6, 1.6, [f"{int(N['params_B3'] / N['params_ours'])}× smaller.", f"{int(N['ms_B3'] / N['ms_ours'])}× faster."], 40, INK, True, spacing=4)
    text(s, rx + 0.03, 5.15, 3.5, 1.2, [f"{mparams(N['params_ours'])} vs {mparams(N['params_B3'])} parameters",
                                        f"{f(N['ms_ours'])} vs {f(N['ms_B3'])} ms per frame"], 16, GREY, spacing=2)

    # 20 ------------------------------------------------------------ demo
    import csv as _csv
    picks = list(_csv.DictReader(open(os.path.join(RES, "demo", "real_frames.csv"))))
    gains = sorted(float(r["gain"]) for r in picks)
    allg = sorted(float(r["gain"]) for r in _csv.DictReader(open(os.path.join(ROOT, "runs", "demo_pick", "frame_scores.csv"))))
    cm = {(r["method"], r["split"]): float(r["f1"]) for r in _csv.DictReader(open(os.path.join(RES, "culane_mix.csv")))}
    s = d.slide([
        "Live demo, recorded from the running app (demo/app.py) on one GPU; about 45 s, file results/demo/osr_live_demo.mp4.",
        "Part 1, Cast a shadow: we paint a shadow on a test road (known map). YOLOP sees a phantom car in it (red); after our removal it is gone. "
        "This patch was chosen as one where that happens; most phantoms in that search were not removed (YOLOP results slide).",
        "Part 2, real dash-cam frames (CULane): step 1, the SILT detector marks every shadow (amber); step 2, keep only shadows on the road "
        "(drivable area grown 25 px, minus vehicles and the hood, patches > 0.5% of the image), blue; step 3, the mask-robust model removes them. "
        "The heatmap shows the brightness added on a fixed scale; the slider wipes between camera and output.",
        f"Honest note: the frames were picked by a fixed rule (top 10 by brightness gain in solid road shadows, no drop in lane F1), so they are best cases: "
        f"they gain +{gains[0]:.0f} to +{gains[-1]:.0f} brightness levels inside the map, the median frame +{allg[len(allg) // 2]:.0f}.",
        f"On the 300 real shadow test frames, lane F1 with the new road map: our model {100 * cm[('ours_road25_s0', 'shadow_300')]:.2f}, "
        f"mask-robust {100 * cm[('robust_road25', 'shadow_300')]:.2f}, raw {100 * cm[('raw', 'shadow_300')]:.2f} % (README, real roads table).",
        "If the video does not play: click it, or open the mp4 file."])
    title(s, "Live demo.")
    text(s, MX, 1.2, CW, 0.4, "Runs live on one GPU: demo/app.py", 16, GREY)
    demo = os.path.join(RES, "demo", "osr_live_demo.mp4")
    poster = os.path.join(RES, "demo", "poster_live.png")
    vh = SH - 1.75 - 0.25
    vw = vh * 16 / 9
    s.shapes.add_movie(demo, Inches((SW - vw) / 2), Inches(1.75), Inches(vw), Inches(vh), poster_frame_image=jpg(poster, 1920, 92), mime_type="video/mp4")

    # 21 ------------------------------------------------------------ phantom gone
    s = d.slide([
        f"Same image as slide 4. After our removal YOLOP no longer reports the phantom (all 3 seeds); the real pickup is still found.",
        f"Dark-shadow test, YOLOP: phantoms {f(N['ph_in_hard'])} -> {ph_s} per 100 images (mean of 3 seeds {f(N['ph_ours_hard'], 3)}; clean photos "
        f"{f(N['ph_clean_hard'])}); road mIoU {f(N['miou_in_hard'])} -> {f(N['miou_ours_hard'])} %.",
        f"Lanes, our shadows on CULane frames: F1 {f(N['lane_csyn_in'])} -> {f(N['lane_csyn_ours'])} % (no shadow {f(N['lane_csyn_clean'])}).",
        f"Main (lighter) test set: phantoms {f(N['y_in_test_phantom_per100'], 2)} shadowed vs {f(N['y_ours_test_phantom_per100'], 2)} Ours, i.e. no gain there (backup).",
        "All under synthetic shadows with exact maps; on real roads the shadow map is the limit (slide 19)."])
    title(s, "The phantom is gone.")
    pw = (CW - 0.15) / 2
    phh = pw * 9 / 16
    text(s, MX, 1.3, pw, 0.4, "What the car sees", 18, INK, True)
    text(s, MX + pw + 0.15, 1.3, pw, 0.4, "After our removal", 18, BLUE, True)
    pic(s, os.path.join(FIG, "phantom_in.png"), MX, 1.72, pw)
    pic(s, os.path.join(FIG, "phantom_ours.png"), MX + pw + 0.15, 1.72, pw)
    trio = [("fake obstacles / 100 images", f(N["ph_in_hard"]), ph_s), ("road found (mIoU %)", f(N["miou_in_hard"]), f(N["miou_ours_hard"])),
            ("lanes found (F1 %)", f(N["lane_csyn_in"]), f(N["lane_csyn_ours"]))]
    y0 = 1.72 + phh + 0.35
    for i, (lab, a_, b_) in enumerate(trio):
        x = MX + i * 3.95
        text(s, x, y0, 3.9, 0.8, [[(a_, {"color": MUTED}), ("  →  ", {"color": MUTED, "size": 28}), (b_, {"color": BLUE})]], 44, INK, True)
        text(s, x + 0.02, y0 + 0.8, 3.8, 0.4, lab, 18, GREY)
    text(s, MX, y0 + 1.35, CW, 0.4, "YOLOP, dark-shadow test, 288 images, Ours = 3 seeds  ·  lanes: UFLDv2, 300 CULane frames with our shadows", 15, MUTED)

    # 22 ------------------------------------------------------------ happy car
    s = d.slide([
        "Back to our car: with the shadow removed it drives through the same shadow.",
        "Fair caveat: in our tests this holds with a good shadow map; real-world shadow maps are the next step."], bg=BG)
    pic(s, os.path.join(FIG, "car_happy_end.png"), 0, 0, SW, SH, keep_png=True)
    text(s, 4.2, 0.75, 6.0, 1.8, ["It doesn't brake for", "shadows anymore."], 48, INK, True)

    # 23 ------------------------------------------------------------ findings
    s = d.slide([
        f"1. Oracle on validation, 8-px windows: amplitude-only repair {f(N['amp8'])} dB vs phase-only {f(N['ph8'])} dB (input {f(N['shadowed_val'])}).",
        f"2. Ours {pm(P)} dB inside the shadow (test, 3 seeds); {sgn(dB3[0], 1)} dB over ShadowFormer, 95% CI [{sgn(dB3[1], 1)}, {sgn(dB3[2], 1)}]; "
        f"{sgn(dA1[0])} dB over the same-size spatial-only network; phase edits {sgn(-dA3[0])} dB (not significant).",
        f"3. {N['params_ours']:,} parameters, {f(N['ms_ours'])} ms / {f(N['fps_ours'], 0)} FPS at 640×360 on {N['gpu']}.",
        f"Downstream: phantoms {f(N['ph_in_hard'])} -> {ph_s} per 100 images on dark shadows; lane F1 {f(N['lane_csyn_in'])} -> {f(N['lane_csyn_ours'])} under our shadows."])
    kicker(s, "Major findings", 0.75)
    lines = [[("Locally, shadows live in the ", {}), ("Fourier amplitude", {"color": BLUE}), (".", {})],
             [(f"{f(N['amp8'])} vs {f(N['ph8'])} dB", {"color": GREY, "bold": False, "size": 22}),
              (" when only the amplitude or only the phase is repaired (oracle)", {"color": GREY, "bold": False, "size": 22})],
             [("Amplitude-only editing: ", {}), (f"{f(P[0])} dB", {"color": BLUE}), (".", {})],
             [(f"+{dB3[0]:.1f} dB over ShadowFormer, 95% CI [{sgn(dB3[1], 1)}, {sgn(dB3[2], 1)}]", {"color": GREY, "bold": False, "size": 22})],
             [("Small and real-time: ", {}), (f"{mparams(N['params_ours'])} parameters, {f(N['fps_ours'], 0)} FPS", {"color": BLUE}), (".", {})],
             [(f"{int(N['params_B3'] / N['params_ours'])}× smaller and {int(N['ms_B3'] / N['ms_ours'])}× faster than ShadowFormer", {"color": GREY, "bold": False, "size": 22})]]
    for k in range(3):
        text(s, MX, 1.45 + k * 1.65, CW, 1.4, [lines[2 * k], lines[2 * k + 1]], 34, INK, True, spacing=6)

    # 24 ------------------------------------------------------------ limitations, next, thank you
    s = d.slide([
        f"Mask quality on real roads: with an estimated shadow map, lane F1 on real shadow frames goes {f(N['lane_real_raw'], 2)} -> {f(N['lane_real_ours'], 2)}; "
        f"a generic detector (SILT) marks dark cars, trees and the hood as shadow.",
        "Training shadows are synthetic (rendered on real photos); real shadows have colour casts and soft, complex edges.",
        "Next step: a shadow detector trained for roads (or trained jointly with the remover on road data).",
        "Thank the audience; backup slides follow (tables, examples, runtime, sources)."])
    kicker(s, "Limitations and next steps", 0.75)
    lim = [[("Real roads: ", {"bold": True}), (f"the shadow map is the limit (lane F1 {f(N['lane_real_raw'], 2)} → {f(N['lane_real_ours'], 2)}).", {})],
           [("Training data: ", {"bold": True}), ("our shadows are synthetic.", {})],
           [("Next: ", {"bold": True, "color": BLUE}), ("a road-specific shadow detector.", {})]]
    text(s, MX, 1.4, CW, 2.6, lim, 28, INK, False, spacing=14)
    text(s, MX, 4.55, CW, 1.6, "Thank you.", 88, INK, True)

    # ------------------------------------------------------------ backup
    def btitle(s, t):
        text(s, MX, 0.55, CW, 0.6, t, 28, INK, True)

    s = d.slide("Backup slides for questions.")
    text(s, MX, 2.9, 8, 1.2, "Backup", 54, INK, True)

    # metrics (moved to backup) ------------------------------------------------------------ metrics
    s = d.slide([
        f"Image quality on {c['test']} synthetic test images against the known shadow-free image; inside = mask ≥ 0.5, outside = the rest. "
        "PSNR in dB (higher is better; +3 dB ≈ half the squared error), SSIM 0-1, RMSE on 0-255.",
        "YOLOP (End-to-end weights) on the processed images: drivable-area mIoU = mean IoU of the two classes (drivable / not) "
        "against the BDD100K label; vehicle mAP@0.5 over car, bus, truck, train.",
        "Missed in shadow: real vehicles with > 50% of their box inside the shadow and no detection at IoU 0.5. "
        "Phantom: detection (confidence ≥ 0.25) with > 50% of its box in shadow and IoU < 0.3 with every real vehicle, per 100 images.",
        "Lane F1: UFLDv2 (ResNet-34, CULane weights), CULane protocol: lanes drawn 30 px wide, a match needs IoU ≥ 0.5."])
    btitle(s, "What we measure")
    body = [(GROUP, "Image quality (288 synthetic test images, known shadow-free truth)"),
            ["PSNR · SSIM · RMSE", "pixel error and structure", "inside the shadow (mask ≥ 0.5), outside, and whole image"],
            (GROUP, "Driving model: YOLOP"),
            ["Drivable mIoU", "road found", "IoU of drivable / not-drivable vs the BDD100K label, averaged"],
            ["Vehicle mAP@0.5", "cars found", "average precision, a match needs IoU ≥ 0.5"],
            ["Missed in shadow", "cars lost", "real car > 50% in shadow, not detected"],
            ["Phantoms / 100 images", "fake obstacles", "box > 50% in shadow, IoU < 0.3 with every real car"],
            (GROUP, "Lane detector: UFLDv2"),
            ["Lane F1", "lanes found", "CULane protocol: 30-px-wide lanes, a match needs IoU ≥ 0.5"]]
    table(s, MX, 1.45, [3.0, 2.85, 5.88], ["Metric", "Question", "How it is computed"], body, 16, 0.47, align=["l", "l", "l"])

    # full image quality
    full = [("B0  No removal", "B0"), ("B1  Classical relighting", "B1"), ("B2  Fourier swap", "B2"), ("B3  ShadowFormer", "B3"),
            ("A1  Spatial-only U-Net", "A1conv"), ("A3  Amplitude + phase", "A3conv"), ("A2  Ours", OURS),
            ("Ours, mask-robust", "robust"), ("Ours, joint mask prediction", "joint")]
    body = []
    for lab, m in full:
        body.append([lab, iq(m)[2] if iq(m) else "–", pm(iq(m)), pm(iq(m, field="ssim_in"), 4), pm(iq(m, field="rmse_in")), pm(iq(m, field="psnr_all")),
                     pm(iq(m, "test_hard")), pm(iq(m, mode="estimated"))])
    s = d.slide(f"Synthetic test, {c['test']} images. Learned: mean ± std over seeds (n). RMSE on 0-255 inside the shadow. Dark = k {N['hard_k'][0]}–{N['hard_k'][1]}. "
                "Estimated = shadow map from the brightness rule instead of the exact one. Mask-robust and joint variants: 1 seed. Source: results/image_quality.csv.")
    btitle(s, "Image quality, full table")
    table(s, MX, 1.35, [2.75, 0.45, 1.45, 1.65, 1.3, 1.4, 1.38, 1.35], ["Method", "n", "PSNR in", "SSIM in", "RMSE in", "PSNR all", "Dark PSNR in", "Est. mask"],
          body, 14, 0.46, best=best_cells(body, [2, 3, 5, 6, 7], ["max"] * 5) | best_cells(body, [4], ["min"]), ours_rows={6})

    # mask robustness full
    modes = ["exact", "erode3", "erode7", "erode15", "dilate3", "dilate7", "dilate15", "noisy", "estimated"]
    body = []
    for lab, m in (("B1  Classical", "B1"), ("B3  ShadowFormer", "B3"), ("A2  Ours", OURS), ("Ours, mask-robust", "robust")):
        body.append([lab] + [f(iq(m, mode=mm)[0]) if iq(m, mode=mm) else "–" for mm in modes])
    s = d.slide("PSNR inside the true shadow when the model is given a degraded shadow map. Ours: mean of 3 seeds; others 1 run. Source: results/image_quality.csv.")
    btitle(s, "Shadow-map quality, PSNR inside shadow (dB)")
    table(s, MX, 1.35, [2.5] + [1.025] * 9, ["Model", "Exact", "Erode 3", "Erode 7", "Erode 15", "Dilate 3", "Dilate 7", "Dilate 15", "Noisy", "Estim."],
          body, 15, 0.5, best=best_cells(body, list(range(1, 10)), ["max"] * 9), ours_rows={2})

    # bootstrap full
    body = []
    for sp, sl in (("test", "Main test"), ("test_hard", "Dark-shadow test")):
        body.append((GROUP, sl))
        for b, lab in (("B1", "Ours − B1  Classical"), ("B3", "Ours − B3  ShadowFormer"), ("A1conv", "Ours − A1  Spatial-only"),
                       ("A3conv", "Ours − A3  Amplitude + phase")):
            r1, r2 = N["bs"][(OURS, b, "psnr_in", sp)], N["bs"][(OURS, b, "ssim_in", sp)]
            body.append([lab, sgn(float(r1["mean_diff"])), f"[{sgn(float(r1['ci_lo']))}, {sgn(float(r1['ci_hi']))}]", f"{float(r1['p_le_0']):.3f}",
                         sgn(float(r2["mean_diff"]), 4), f"[{sgn(float(r2['ci_lo']), 4)}, {sgn(float(r2['ci_hi']), 4)}]"])
    s = d.slide(f"Paired bootstrap over the {c['test']} test images, {N['n_boot']:,} resamples; learned models averaged over 3 seeds per image first. "
                "P(≤0) = fraction of resamples where Ours is not better. Source: results/bootstrap.csv.")
    btitle(s, "Paired bootstrap, Ours minus each method")
    table(s, MX, 1.35, [3.6, 1.3, 2.25, 1.15, 1.45, 2.0], ["Comparison", "Δ PSNR in", "95% CI", "P(≤0)", "Δ SSIM in", "95% CI"],
          body, 15, 0.44)

    # YOLOP full
    body = []
    for sp, sl in (("hard", "Dark-shadow test"), ("test", "Main test")):
        body.append((GROUP, sl))
        for lab, k in (("Clean (reference)", "clean"), ("Shadowed", "in"), ("B1  Classical", "B1"), ("B3  ShadowFormer", "B3"), ("Ours", "ours")):
            body.append([lab, f(N[f"y_{k}_{sp}_drivable_miou"], 2), f(N[f"y_{k}_{sp}_map50"], 2), f(N[f"y_{k}_{sp}_missed_in_shadow_rate"], 1),
                         f(N[f"y_{k}_{sp}_phantom_per100"], 2)])
    s = d.slide("YOLOP End-to-end weights, 288 images per test set. Ours: mean of 3 seeds. Phantom and missed-in-shadow definitions on the metrics slide. "
                "On the main (lighter) test set the shadowed input has few phantoms and Ours does not reduce them. Source: results/yolop.csv.")
    btitle(s, "YOLOP on synthetic shadows")
    table(s, MX, 1.35, [3.6, 2.0, 2.0, 2.1, 2.03], ["Image", "Road mIoU (%)", "Car mAP@0.5 (%)", "Missed in shadow (%)", "Phantoms / 100"],
          body, 15, 0.42, ours_rows={5, 11}, muted_rows={0, 6})

    # CULane full
    spec = [("Official lists", "Normal split, raw", "raw", "normal_full"), ("Official lists", "Shadow split, raw", "raw", "shadow_full"),
            ("Our shadows (300)", "Clean frames", "raw", "csynth"), ("Our shadows (300)", "Shadowed input", "shadowed", "csynth"),
            ("Our shadows (300)", "Ours, exact maps (3 seeds)", "csyn_" + OURS, "csynth"),
            ("Real shadow (300)", "Input", "raw", "shadow_300"), ("Real shadow (300)", "Ours + brightness-rule map (3 seeds)", OURS, "shadow_300"),
            ("Real shadow (300)", "Ours mask-robust + SILT map", "robust_silt", "shadow_300"),
            ("Real shadow (300)", "Classical + SILT map", "B1_silt", "shadow_300"), ("Real shadow (300)", "ShadowFormer + SILT map", "B3_silt", "shadow_300"),
            ("Real normal (300)", "Input", "raw", "normal_300"), ("Real normal (300)", "Ours + brightness-rule map (3 seeds)", OURS, "normal_300")]
    base = {"csynth": f1("shadowed", "csynth")[0], "shadow_300": f1("raw", "shadow_300")[0], "normal_300": f1("raw", "normal_300")[0]}
    body = []
    for st, lab, m, sp in spec:
        v = f1(m, sp)[0]
        dl = "" if sp not in base or m in ("raw", "shadowed") else sgn(v - base[sp])
        body.append([st, lab, f(v, 2), dl])
    s = d.slide("UFLDv2 ResNet-34 (CULane weights). 'Our shadows' = our renderer on 300 CULane normal frames, exact maps. Real = fixed 300-frame subsets "
                "of the official lists. SILT = pretrained shadow detector. Source: results/culane_f1.csv.")
    btitle(s, "Lane detection, CULane F1 (%)")
    table(s, MX, 1.35, [3.1, 5.5, 1.5, 1.63], ["Frames", "Method", "F1", "Δ vs input"], body, 15, 0.41,
          align=["l", "l", "r", "r"])

    # typical examples
    tp = f2["examples"]
    s = d.slide("Fixed-percentile rule: test images at the 20th / 40th / 60th / 80th percentile of Ours (seed 0) PSNR inside the shadow "
                f"({', '.join(f'{v:.1f}' for _, v in tp['percentile'])} dB). Labels: PSNR inside the shadow per method.")
    btitle(s, "Typical results (20th / 40th / 60th / 80th percentile of Ours)")
    _example_slide(s, os.path.join(FIG, "typical_rows.jpg"))

    s = d.slide("The three test images with the lowest Ours (seed 0) PSNR inside the shadow "
                f"({', '.join(f'{v:.1f}' for _, v in tp['hardest'])} dB): large dark shadows over textured road; residual darkening remains.")
    btitle(s, "Hardest cases (lowest PSNR for Ours)")
    _example_slide(s, os.path.join(FIG, "hardest_rows.jpg"))

    # real frames with road-restricted masks
    rp = N["real_picks"]
    s = d.slide("Real CULane shadow frames. Shadow map = SILT detector output restricted to the road: YOLOP drivable area (grown 6 px), minus "
                "vehicle boxes and the car's hood (scripts/road_masks.py). Model: mask-robust Ours. " + rp["rule"] +
                " Illustration only, not a score (lane F1 numbers on the CULane table).")
    btitle(s, "Real roads with a road-only shadow map")
    gp = os.path.join(FIG, "grid_real2.png")
    pic(s, gp, MX, 1.4, CW)

    # dataset
    rr = man["removed_reasons"]
    data = [["Clear-day BDD100K validation images", f"{man['n_source']:,}"], ["Removed: road < 1% of the image", rr.get("road<1%", 0)],
            ["Removed: no room for a tree shadow", rr.get("no_place:tree", 0)], ["Removed: no room for a pole shadow", rr.get("no_place:pole", 0)],
            ["Kept", f"{man['n_kept']:,}"], ["Train / val / test", f"{c['train']:,} / {c['val']} / {c['test']}"],
            [f"Training crops {man['crop']} px, main renderer", f"{N['crops_v1']:,}"], [f"Training crops {man['crop']} px, second renderer", f"{N['crops_v2']:,}"],
            ["Shadow strength k, main test", f"{man['k_range'][0]}–{man['k_range'][1]}"], ["Shadow strength k, dark test", f"{N['hard_k'][0]}–{N['hard_k'][1]}"],
            ["Image size", f"{man['size'][0]} × {man['size'][1]}"]]
    s = d.slide("The original dataset code was not available, so the dataset was rebuilt from the written specification with fixed seeds; "
                "counts differ slightly from the progress report. Source: data/splits/manifest.json and render_*.jsonl.")
    btitle(s, "Dataset regeneration")
    table(s, MX, 1.35, [5.6, 2.4], ["", "Count"], data, 16, 0.43)

    # runtime
    names = {"B1": "B1  Classical relighting", "B2": "B2  Fourier swap", "B3": "B3  ShadowFormer", "A1": "A1  Spatial-only U-Net",
             "A2": "A2  Ours", "A3": "A3  Amplitude + phase"}
    prm = {"B3": N["params_B3"], "A1": N["params_A1"], "A2": N["params_ours"], "A3": N["params_A3"]}
    body = [[names[r["method"]], r["device"], f(float(r["ms"])), f(float(r["fps"])), mparams(prm[r["method"]]) if r["method"] in prm else "–"]
            for r in rows("runtime.csv")]
    s = d.slide(f"Batch 1, 640×360, median over {N['rt_n']} timed frames after warm-up (scripts/runtime.py). Shared GPU, so approximate. "
                "ShadowFormer parameters counted from its released weights file. Source: results/runtime.csv, results/train_runs.csv.")
    btitle(s, "Runtime and size")
    table(s, MX, 1.35, [3.6, 3.3, 1.6, 1.5, 1.73], ["Method", "Device", "ms / frame", "FPS", "Parameters"], body, 16, 0.46,
          ours_rows={[i for i, r in enumerate(body) if r[0] == names["A2"]][0]})

    # public benchmarks (extra, run after the results freeze)
    bench, pub = rows("bench.csv"), rows("bench_published.csv")
    if any(r["method"] == "ours" for r in bench):
        body = []
        for ds, dn in (("istd_plus", "ISTD+"), ("srd", "SRD"), ("ins", "INS"), ("wsrd_plus", "WSRD+")):
            rs = [r for r in bench if r["ds"] == ds]
            if not rs:
                continue
            body.append((GROUP, dn))
            for meth, lab in (("input", "Input (no removal)"), ("ours", "Ours (A2), trained on this set")):
                v = [r for r in rs if r["method"] == meth and r["protocol"] == "256"]
                if not v:
                    continue
                g = lambda k: [float(r[k]) for r in v]
                cell = lambda k, dd=2: (pm((mean(g(k)), float(np.std(g(k), ddof=1)) if len(g(k)) > 1 else None), dd)
                                        if meth == "ours" else f(g(k)[0], dd))
                mk = {"dataset": "dataset", "diff": "from image pair"}[v[0]["mask"]] if meth == "ours" else "–"
                body.append([lab, mk, str(len(v)) if meth == "ours" else "–", cell("psnr_all"), cell("ssim_all", 3), cell("lab_in"), cell("lab_all")])
            for r in pub:
                if r["ds"] == ds:
                    body.append(["StableShadowRemoval, reported", "none", "–", f(float(r["psnr_all"]), 2), f(float(r["ssim_all"]), 3), "–", "–"])
        s = d.slide("Extra experiment, run after the results freeze. Ours trained on each benchmark's train set with the final recipe (A2, 50k "
                    "iterations, lr 4e-4, no tuning on these sets), tested on its test set; mean ± std over seeds. 256×256 protocol; LAB error = mean "
                    "absolute LAB difference. Ours needs a shadow map: ISTD+ ships one; for SRD it is derived from the shadow / shadow-free pair "
                    "(IoU 0.90 vs the real ISTD+ masks), close to an oracle map. StableShadowRemoval (Xu et al., CVPR 2025, latent diffusion "
                    "built on Stable Diffusion 2) uses no map; its numbers are from its README and the protocol may differ. INS and WSRD+ could not be downloaded. "
                                        "Reading: Ours removes most of the shadow on both sets but stays below the diffusion model, more so on SRD, while using a shadow map it does not need. "
                    "Source: results/bench.csv, results/bench_published.csv.")
        btitle(s, "Public shadow-removal benchmarks (extra)")
        table(s, MX, 1.35, [3.55, 1.75, 0.75, 1.5, 1.45, 1.45, 1.28], ["Method", "Shadow map", "Seeds", "PSNR", "SSIM", "LAB err. shadow", "LAB err. all"],
              body, 15, 0.44, ours_rows={i for i, r in enumerate(body) if r[0].startswith("Ours")})
        text(s, MX, 1.35 + 0.44 * (len(body) + 1) + 0.3, CW, 1.0,
             "Run after the results freeze; 256×256 protocol. Ours is given a shadow map (SRD: derived from the shadow / shadow-free pair); "
             "StableShadowRemoval needs none, and its numbers are copied from its README.", 15, MUTED)

    # sources
    s = d.slide("References for questions.")
    btitle(s, "Sources")
    src = ["NHTSA ODI, PE22002 closing report: " + NHTSA_URL,
           "BDD100K: Yu et al., CVPR 2020 (clear-day validation images, drivable-area labels)",
           "CULane: Pan et al., AAAI 2018 (official test lists, shadow and normal categories)",
           "YOLOP: Wu et al., Machine Intelligence Research 2022 (End-to-end weights)",
           "UFLDv2: Qin et al., TPAMI 2022 (CULane ResNet-34 weights)",
           "ShadowFormer: Guo et al., AAAI 2023 (ISTD+ weights)",
           "SILT shadow detector: Yang et al., ICCV 2023 (pretrained weights)",
           "FDA (Fourier domain adaptation): Yang and Soatto, CVPR 2020 (low-frequency amplitude swap, our B2)",
           "ISTD+: Le and Samaras, ICCV 2019; SRD: Qu et al., CVPR 2017; StableShadowRemoval: Xu et al., CVPR 2025 (extra benchmark slide)"]
    text(s, MX, 1.4, CW, 5.4, src, 18, INK, spacing=10)
    return d


def _example_slide(s, path):
    heads = ["Input", "B1 Classical", "B3 ShadowFormer", "Ours", "Ground truth"]
    w = CW
    cw = w * 640 / (5 * 640 + 4 * 14)
    for j, h in enumerate(heads):
        text(s, MX + j * (cw + w * 14 / (5 * 640 + 4 * 14)), 1.3, cw, 0.4, h, 16, BLUE if h == "Ours" else INK, True)
    pic(s, path, MX, 1.72, w)


HAND_EDITS = ("7e61bbd", (8, 9))   # commit holding the hand-edited architecture slides (9-10): notes and picture positions


def keep_hand_edits(prs):
    """Copy the speaker notes and shape geometry of the hand-edited slides from the committed deck, so that
    regenerating the deck does not undo them."""
    import copy
    import io
    rev, idx = HAND_EDITS
    blob = subprocess.run(["git", "-C", ROOT, "show", f"{rev}:results/slides/OSR_story.pptx"], capture_output=True, check=True).stdout
    src = Presentation(io.BytesIO(blob))
    for i in idx:
        a, b = src.slides[i], prs.slides[i]
        assert [x.name for x in a.shapes] == [y.name for y in b.shapes], f"slide {i + 1} layout changed"
        for x, y in zip(a.shapes, b.shapes):
            y.left, y.top, y.width, y.height = x.left, x.top, x.width, x.height
        ta, tb = a.notes_slide.notes_text_frame._txBody, b.notes_slide.notes_text_frame._txBody
        tb.getparent().replace(tb, copy.deepcopy(ta))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no_pdf", action="store_true")
    ap.add_argument("--png", default=None)
    a = ap.parse_args()
    N = numbers()
    d = build(N)
    keep_hand_edits(d.prs)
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
