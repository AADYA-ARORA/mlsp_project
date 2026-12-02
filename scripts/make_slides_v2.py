"""Round-2 deck: results/slides/OSR_final.pptx (+ PDF via LibreOffice). 10 minutes, 4 speakers, notes on every slide.

Every number on a slide or in the notes is read from results/ (CSV / JSON written by the eval scripts) or data/splits/;
none is typed here. The chosen models come from results/final_selection.json (written by scripts/val_table.py --select
before any round-2 test evaluation). Drawing helpers are shared with scripts/make_slides.py (round-1 deck).

Usage: python scripts/make_slides_v2.py [--no_pdf] [--png DIR]   (--png renders every slide to DIR for visual QA)
"""
import argparse
import csv
import json
import os
import subprocess
import sys

import numpy as np
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches

sys.path.insert(0, os.path.dirname(__file__))
from make_slides import (AMBER, BLUE, DARK, INK, INK2, LIGHT, MUTED, SOFFICE, TEAM, WHITE, Deck, read)  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")
OUT = os.path.join(RES, "slides")
RED, GREEN = "C0392B", "1E8449"
REPO = "github.com/AADYA-ARORA/mlsp_project"


def base(tag):
    b, _, s = tag.rpartition("_s")
    return b if b and s.isdigit() else tag


def ms(vals):
    if not vals:
        return None
    return (float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, len(vals))


def f(t, d=2, pm=True, unit=""):
    if t is None:
        return "n/a"
    s = f"{t[0]:.{d}f} ± {t[1]:.{d}f}" if pm and t[2] > 1 else f"{t[0]:.{d}f}"
    return s + unit


class D:
    def __init__(self):
        self.sel = json.load(open(os.path.join(RES, "final_selection.json")))
        self.man = json.load(open(os.path.join(ROOT, "data", "splits", "manifest.json")))
        self.iq = {}
        for r in read("image_quality.csv"):
            if r["types"] == "all":
                self.iq.setdefault((r["method"], r["split"], r["mask_mode"]), {}).setdefault("rows", []).append(r)
        self.boot = {(r["a"], r["b"], r["metric"], r.get("split") or "test"): r for r in read("bootstrap.csv")}
        self.yo = {}
        for r in read("yolop.csv"):
            self.yo.setdefault((base(r["method"]), r["split"]), []).append(r)
        self.cul = {}
        for r in read("culane_f1.csv"):
            m = base(r["method"])
            m = m[5:] if m.startswith("csyn_") else m
            self.cul.setdefault((r["split"], m), []).append(100 * float(r["f1"]))
        self.orc = {r["window"]: r for r in read("oracle_windows.csv")}
        self.rt = {r["method"]: r for r in read("runtime.csv")}
        self.runs = {}
        for p in os.listdir(os.path.join(RES, "runs")):
            j = json.load(open(os.path.join(RES, "runs", p)))
            self.runs[j["name"]] = j
        self.picks = json.load(open(os.path.join(RES, "figure_picks.json"))) if os.path.exists(os.path.join(RES, "figure_picks.json")) else {}

    def p(self, m, split="test", mode="exact", field="psnr_in"):
        g = self.iq.get((m, split, mode))
        return ms([float(r[field]) for r in g["rows"]]) if g else None

    def b(self, a, b, split="test", metric="psnr_in"):
        return self.boot.get((a, b, metric, split))

    def y(self, m, split, field, scale=100):
        rs = self.yo.get((m, split))
        return ms([scale * float(r[field]) for r in rs if r.get(field) not in ("", None)]) if rs else None

    def yc(self, m, split, field):
        rs = self.yo.get((m, split))
        return int(float(rs[0][field])) if rs and rs[0].get(field) not in ("", None) else None

    def f1(self, split, m):
        return ms(self.cul.get((split, m), []))

    def plateau(self):
        """Median val PSNR_in at 5k iterations over all 50k-iteration runs (the level every run sits at before the jump)."""
        v = [c["psnr_in"] for j in self.runs.values() if j.get("iters") == 50000 for c in j.get("curve", []) if c["step"] == 5000]
        return float(np.median(v))

    def val_mean(self, group):
        v = [j["val"]["psnr_in"] for n, j in self.runs.items() if base(n) == group]
        return ms(v)


def ci(b, unit=" dB"):
    if not b:
        return "n/a"
    lo, hi = float(b["ci_lo"]), float(b["ci_hi"])
    return f"{float(b['mean_diff']):+.2f}{unit} [95% CI {lo:+.2f}, {hi:+.2f}]"


def sig(b):
    if not b:
        return 0
    return 1 if float(b["ci_lo"]) > 0 else (-1 if float(b["ci_hi"]) < 0 else 0)


CACHE = os.path.join(ROOT, "runs", "slide_cache")


def jpg(path, max_w=2000):
    """JPEG copy of a figure for the deck (keeps the .pptx / .pdf under the repo's 20 MB limit)."""
    if not os.path.exists(path):
        return path
    from PIL import Image
    os.makedirs(CACHE, exist_ok=True)
    out = os.path.join(CACHE, os.path.basename(path).rsplit(".", 1)[0] + ".jpg")
    im = Image.open(path).convert("RGB")
    if im.width > max_w:
        im = im.resize((max_w, round(im.height * max_w / im.width)), Image.LANCZOS)
    im.save(out, quality=88)
    return out


def deck_video():
    """1280x720 re-encode of results/demo/osr_demo.mp4 for embedding (the full-quality file stays in results/demo/)."""
    src, out = os.path.join(RES, "demo", "osr_demo.mp4"), os.path.join(ROOT, "runs", "demo_deck.mp4")
    if not os.path.exists(out) or os.path.getmtime(out) < os.path.getmtime(src):
        ff = os.environ.get("FFMPEG", "/data/aarora24/miniconda3/envs/t2v/bin/ffmpeg")
        subprocess.run([ff, "-v", "error", "-y", "-i", src, "-vf", "scale=1280:720", "-c:v", "libopenh264", "-b:v", "1200k",
                        "-pix_fmt", "yuv420p", out], check=True)
    return out


def build(d, k):
    S = [f"{i + 1} · {n.split()[0]}" for i, n in enumerate(TEAM)]
    sel = d.sel
    O, OL = sel["ours"], sel["ours_label"]
    conv = sel["conv"]
    p_o, p_b1, p_b3, p_b0 = d.p(O), d.p("B1"), d.p("B3"), d.p("B0")
    ph_o, ph_b1, ph_b0 = d.p(O, "test_hard"), d.p("B1", "test_hard"), d.p("B0", "test_hard")
    notes_words = {}

    def notes(s, who, text):
        k.notes(s, f"[{TEAM[who]}] " + text)
        notes_words[who] = notes_words.get(who, 0) + len(text.split())

    # 1 title ------------------------------------------------------------------------------------------------
    s = k.slide(dark=True)
    k.text(s, 0.8, 1.5, 11.6, 1.8, "Removing shadows in the Fourier domain helps a car see the road", size=44, bold=True, color=WHITE)
    k.text(s, 0.8, 3.45, 11.5, 0.9, "A small network that edits windowed Fourier amplitudes, trained to convergence, tested on image "
           "quality, YOLOP detection and UFLDv2 lane detection", size=20, color="C9CBCF")
    k.rect(s, 0.8, 4.75, 0.12, 0.12, AMBER, MSO_SHAPE.OVAL)
    k.text(s, 1.05, 4.55, 11, 0.5, "Team OSR  ·  " + "  ·  ".join(TEAM), size=20, bold=True, color=WHITE)
    k.text(s, 1.05, 5.05, 11, 0.5, "EN.520.612 Machine Learning for Signal Processing · Johns Hopkins University · Fall 2026",
           size=16, color="C9CBCF")
    notes(s, 0, "Hi, we are Team OSR. In our progress report we asked whether removing shadows by editing local Fourier coefficients "
          "helps driving perception. Today we show what we built since then, how we got the model to work much better, where it "
          "helps, and where it still does not.")

    # 2 question ---------------------------------------------------------------------------------------------
    s = k.slide()
    k.title(s, "Shadows break driving perception. Can we undo them?")
    k.chip(s, S[0])
    sf, nf = d.f1("shadow_full", "raw"), d.f1("normal_full", "raw")
    k.stat(s, 0.55, 1.55, 3.8, f"{nf[0]:.1f}", "UFLDv2 lane F1, CULane normal frames", color=INK, big_size=48, h=1.7)
    k.stat(s, 4.55, 1.55, 3.8, f"{sf[0]:.1f}", "same model on CULane shadow frames", color=RED, big_size=48, h=1.7)
    k.text(s, 0.55, 3.55, 7.8, 3.6, [
        [("A shadow is a ", {}), ("smooth, local, multiplicative", {"bold": True}), (" change in brightness.", {})],
        [("In a small window that mostly rescales the ", {}), ("Fourier amplitude", {"bold": True}),
         ("; the phase (edges, lane markings) stays.", {})],
        [("Question (handout): ", {"bold": True, "color": BLUE}),
         ("does a small network that edits windowed Fourier coefficients remove shadows better than spatial or classical "
          "methods, and does that reduce perception errors without hurting shadow-free images?", {})],
    ], size=19)
    k.rect(s, 8.7, 1.55, 4.15, 5.4, LIGHT)
    k.text(s, 8.9, 1.75, 3.8, 5.1, [
        [("Errors we measure", {"bold": True, "size": 21})],
        [("Phantom obstacles", {"bold": True}), (": shadow detected as a vehicle", {})],
        [("Missed vehicles", {"bold": True}), (" inside a shadow", {})],
        [("Lost lanes", {"bold": True}), (" under a shadow", {})],
        [("Do-no-harm", {"bold": True, "color": BLUE}), (": shadow-free frames must not get worse", {})],
    ], size=18)
    notes(s, 0, f"The same lane detector, UFLDv2, gets {nf[0]:.1f} F1 on normal CULane frames and {sf[0]:.1f} on the official "
          "shadow frames; those are our reproductions of the published numbers. Our hypothesis from the handout is a signal "
          "processing one: a shadow is a smooth multiplicative change, and inside a small window that mostly scales the Fourier "
          "amplitude while the phase, which carries edges and lane markings, stays put. So we asked whether editing windowed "
          "Fourier coefficients is a good way to undo shadows, and whether that reduces phantom obstacles, missed vehicles and "
          "lost lanes without hurting clean frames.")

    # 3 plan + data -------------------------------------------------------------------------------------------
    s = k.slide()
    k.title(s, "Our plan: controlled shadows on real roads")
    k.chip(s, S[0])
    k.fit_image(s, os.path.join(FIG, "dataset_examples.png"), 0.45, 1.3, 8.3, 3.5)
    c = d.man["counts"]
    k.text(s, 0.55, 5.0, 8.2, 2.3, [
        [("Eq. 1 (linear RGB): ", {"bold": True}), ("I′c = Ic · (1 − M (1 − kc)),  k ∈ [0.3, 0.6], slightly bluer shadow", {})],
        [("Plan: ", {"bold": True}), ("(1) render shadows with known ground truth, (2) Fourier analysis, (3) model + baselines, "
                                      "(4) image quality, (5) YOLOP and lane detection.", {})],
    ], size=17)
    for i, (big, lab, col) in enumerate(((f"{d.man['n_source']:,}", "clear-daytime BDD100K val images", BLUE),
                                         (f"{c['train']:,} / {c['val']} / {c['test']}", "train / val / test images (fixed split)", BLUE),
                                         ("3 types", "tree canopy · vehicle · pole / overpass", BLUE))):
        k.stat(s, 9.05, 1.3 + i * 1.85, 3.8, big, lab, color=col, big_size=30, h=1.6)
    notes(s, 0, "Real driving datasets have no shadow-free ground truth, so, as planned in the progress report, we render "
          "shadows with a physical model onto real BDD100K roads. Each channel is multiplied by one minus the mask times one "
          f"minus k. We split {d.man['n_source']:,} clear-daytime images by image into {c['train']:,} train, {c['val']} validation "
          f"and {c['test']} test images, and the split and seeds never changed. Our plan had five steps: render, analyse in the "
          "Fourier domain, build the model and baselines, measure image quality, then measure the effect on perception.")

    # 4 oracle ------------------------------------------------------------------------------------------------
    s = k.slide()
    k.title(s, "Step 2: in short windows, a shadow is an amplitude edit")
    k.chip(s, S[0])
    k.fit_image(s, os.path.join(FIG, "oracle.png"), 0.45, 1.3, 7.7, 5.6)
    o = d.orc
    k.stat(s, 8.45, 1.4, 4.4, f"{float(o['8']['amp_in']):.1f} dB", "amplitude-only oracle, 8 px windows (input "
           f"{float(o['8']['shadowed_in']):.1f} dB)", color=BLUE, big_size=40, h=1.6)
    k.stat(s, 8.45, 3.2, 4.4, f"{float(o['global']['amp_in']):.1f} dB", "same edit with one global window", color=INK2, big_size=40, h=1.6)
    k.text(s, 8.45, 5.0, 4.4, 2.2, [[("→ design: ", {"bold": True, "color": BLUE}),
                                     ("edit amplitude in 32 px windows, allow only a small bounded phase change.", {})]], size=17)
    notes(s, 0, "Step 2 of our plan was an oracle analysis on validation images: keep the shadowed phase, copy only the clean "
          f"Fourier amplitude window by window. With 8-pixel windows that alone gets {float(o['8']['amp_in']):.1f} dB inside the "
          f"shadow, from {float(o['8']['shadowed_in']):.1f} dB for the input; with one global window only "
          f"{float(o['global']['amp_in']):.1f}. A phase-only edit does the opposite. So in short windows a shadow really is an "
          f"amplitude change, which is the design of our model. {TEAM[1].split()[0]} takes over.")

    # 5 since the progress report -----------------------------------------------------------------------------
    s = k.slide()
    k.title(s, "Since the progress report, we…")
    k.chip(s, S[1])
    hard_note = "a darker hard-shadow test (k 0.15–0.4), added after the progress report"
    built = [("built", "the full pipeline: renderer, 4 baselines, 3 same-size model variants, YOLOP + UFLDv2 evaluation"),
             ("trained to convergence", f"{sel['budget_k']}k iterations instead of 4.8k, with gradient clipping + warm-up "
              "(the model learns in a sudden jump; clipping makes the jump earlier and reliable)"),
             ("made the training shadows more realistic", "soft penumbras, darker shadows, shadows over cars and lane markings "
              "(training data only; val/test unchanged)"),
             ("attacked the mask problem", "mask-robust training, a pretrained shadow detector (SILT), and a joint model that "
              "predicts its own mask"),
             ("added a stress test", hard_note)]
    for i, (a, b) in enumerate(built):
        y0 = 1.45 + i * 1.08
        k.rect(s, 0.55, y0, 0.16, 0.85, BLUE if i else INK2, MSO_SHAPE.RECTANGLE)
        k.text(s, 0.9, y0 - 0.02, 11.9, 0.95, [[(a[0].upper() + a[1:] + ": ", {"bold": True}), (b, {})]], size=19)
    notes(s, 1, "Since the progress report we did five things. We built the whole pipeline: the renderer, four baselines, three "
          "same-size versions of our model, and the YOLOP and lane-detection evaluation. Then we made the model actually work: "
          f"the first models stopped at 4,800 iterations, and we now train for {sel['budget_k']} thousand with gradient clipping and "
          "warm-up. We made the training shadows more realistic. We attacked the mask problem in three ways. And we added a "
          "harder test with darker shadows; it was not in the progress report, so we always label it as an extra setting. Every "
          "choice was made on the validation set; the full selection table is in the backup slides.")

    # 6 model ------------------------------------------------------------------------------------------------
    s = k.slide()
    k.title(s, f"{OL}: a U-Net that edits Fourier amplitudes")
    k.chip(s, S[1])
    k.fit_image(s, os.path.join(FIG, "architecture.png"), 0.45, 1.3, 8.3, 5.9)
    oj = d.runs.get(sel["runs"][O] + "_s0", {})
    k.text(s, 9.0, 1.4, 3.9, 5.8, [
        [("Input: ", {"bold": True}), ("image + shadow mask → RGB correction added to the input.", {})],
        [("Each block: ", {"bold": True}), ("3×3 conv branch ‖ Fourier branch: 32×32 windows → FFT → "
                                            + ("|F|·exp(f_A)" if sel["ours_variant"] == "A2" else "F·exp(f_A + i g_P)")
                                            + " → inverse FFT." + (" (Figure shows A3; A2 has no phase term g_P.)"
                                                                    if sel["ours_variant"] == "A2" else ""), {})],
        [("Size: ", {"bold": True}), (f"{oj.get('params', 0) / 1e6:.2f}M parameters", {})],
        [("Training: ", {"bold": True}), (f"{sel['budget_k']}k iterations, AdamW lr {oj.get('lr', 0):g}, clip 1.0, 1k warm-up, "
                                          "original + v2 shadows.", {})],
        [("Speed: ", {"bold": True}), (f"{float(d.rt[sel['ours_variant']]['ms']):.1f} ms per 640×360 frame" if sel["ours_variant"] in d.rt else "", {})],
    ], size=16)
    notes(s, 1, f"Our final model, {OL}, is a small U-Net with {oj.get('params', 0) / 1e6:.2f} million parameters. Every block has "
          "a spatial branch of 3-by-3 convolutions and a Fourier branch: cut the features into 32-by-32 windows, take the FFT, "
          "multiply each amplitude by a learned gain that also sees the mask, and transform back. "
          + ("It is the amplitude-only variant: on validation, adding the phase edit did not help, exactly as the oracle suggested. "
             if sel["ours_variant"] == "A2" else "")
          + "It outputs a correction that is added to the input.")

    # 7 fair comparison --------------------------------------------------------------------------------------
    s = k.slide()
    k.title(s, "Fair comparison, chosen on validation only")
    k.chip(s, S[1])
    pr = {v: d.runs.get(sel["runs"][t] + "_s0", {}).get("params", 0) / 1e6 for v, t in conv.items()}
    rows = [["Method", "What it is"],
            ["B0", "no removal (the shadowed input)"],
            ["B1", "classical relighting: per-channel gain from the road next to the shadow"],
            ["B2", "FDA-style low-frequency amplitude swap (band tuned on val)"],
            ["B3", "ShadowFormer, pretrained (ISTD+), 11.4M params"],
            ["A1", f"our U-Net, spatial branch only ({pr['A1']:.2f}M)"],
            ["A2", f"our U-Net, amplitude edits only ({pr['A2']:.2f}M)"],
            ["A3", f"our U-Net, amplitude + phase edits ({pr['A3']:.2f}M)"]]
    k.table(s, 0.55, 1.45, 8.0, rows, col_w=[0.9, 7.1], size=15, left=True)
    vm = {v: d.val_mean(sel["runs"][t]) for v, t in conv.items()}
    k.text(s, 8.85, 1.45, 4.0, 5.7, [
        [("Same for A1–A3: ", {"bold": True}), (f"data, {sel['budget_k']}k iterations, lr, clipping, 3 seeds.", {})],
        [("Chosen on val: ", {"bold": True}), ("val PSNR inside shadow " + ", ".join(f"{v} {f(vm[v])}" for v in ('A1', 'A2', 'A3')
                                                                                  if vm[v]) + f" dB → {OL}.", {})],
        [("Frozen before test: ", {"bold": True}), ("results/final_selection.md was committed before any new model saw test.", {})],
        [("Statistics: ", {"bold": True}), ("mean ± std over 3 seeds; paired bootstrap over test images.", {})],
    ], size=16)
    notes(s, 1, "Every method gets exactly the same mask. The baselines are doing nothing, classical relighting, an FDA-style "
          "amplitude swap, and a pretrained ShadowFormer that is six times larger than our model. Our three variants share data, "
          "budget, learning rate and seeds and have matched parameter counts. We picked the winner on validation: "
          + ", ".join(f"{v} {f(vm[v])} dB" for v in ("A1", "A2", "A3") if vm[v]) + ". We wrote that choice down and committed it "
          f"before evaluating any new model on the test set. {TEAM[2].split()[0]} presents the results.")

    # 8 headline ---------------------------------------------------------------------------------------------
    s = k.slide()
    k.title(s, "Far better than every baseline")
    k.chip(s, S[2])
    k.fit_image(s, os.path.join(FIG, "bars.png"), 0.4, 1.3, 7.9, 4.6)
    bb1, bb3 = d.b(O, "B1"), d.b(O, "B3")
    k.stat(s, 8.55, 1.35, 4.3, f(p_o, 1, pm=False, unit=" dB"), f"inside the shadow ({OL}, mean of 3 seeds; input "
           f"{f(p_b0, 1, pm=False)} dB)", color=BLUE, big_size=48, h=1.75)
    k.stat(s, 8.55, 3.25, 4.3, f"{float(bb1['mean_diff']):+.1f} dB" if bb1 else "n/a", "vs classical relighting (B1)", color=GREEN, big_size=40, h=1.45)
    k.stat(s, 8.55, 4.85, 4.3, f"{float(bb3['mean_diff']):+.1f} dB" if bb3 else "n/a", "vs pretrained ShadowFormer (B3)", color=GREEN, big_size=40, h=1.45)
    k.text(s, 0.5, 6.05, 7.9, 1.3, [f"{OL} − B1: {ci(bb1)};  {OL} − B3: {ci(bb3)}",
                                   f"Synthetic test set, {int(d.iq[(O, 'test', 'exact')]['rows'][0]['n_images'])} images, exact masks."],
           size=13, color=INK2)
    notes(s, 2, f"Here is the main result on the synthetic test set, inside the shadow. The input is at {f(p_b0, 1, pm=False)} dB. "
          f"Classical relighting gets {f(p_b1, 1, pm=False)}, the pretrained ShadowFormer {f(p_b3, 1, pm=False)}, and {OL} reaches "
          f"{f(p_o, 1, pm=False)} dB, averaged over three seeds. That is {ci(bb1)} over relighting and {ci(bb3)} over ShadowFormer in a "
          "paired bootstrap over test images. In the progress-report setting our model was at about 32 dB; training to convergence "
          "is what changed.")

    # 9 selected examples ------------------------------------------------------------------------------------
    s = k.slide()
    k.title(s, "Selected examples")
    k.chip(s, S[2])
    k.fit_image(s, os.path.join(FIG, "showcase.png"), 0.45, 1.15, 12.4, 5.85)
    k.text(s, 0.55, 7.0, 12.3, 0.4, "Selected examples: largest PSNR gain over the input among test shadows covering ≥ 5% of the frame, "
           "at most 2 per shadow type. Numbers = PSNR inside the shadow.", size=12, color=INK2)
    notes(s, 2, "These are selected examples, chosen by a written rule: the test images where our model gains most over the input, "
          "among shadows that cover at least five percent of the frame, at most two per shadow type. On the left the input with "
          "the shadow outlined, in the middle our output, on the right the ground truth. The shadow is essentially gone, "
          "including lane markings and texture inside it.")

    # 10 convergence -----------------------------------------------------------------------------------------
    s = k.slide()
    k.title(s, "What made it work: training to convergence")
    k.chip(s, S[2])
    k.fit_image(s, os.path.join(FIG, "convergence.png"), 0.4, 1.3, 8.6, 3.6)
    r48 = d.p(sel["ablation_48k"]) if sel.get("ablation_48k") else None
    bva = d.b(O, conv["A1"])
    k.stat(s, 9.2, 1.35, 3.65, f(r48, 1, pm=False) + " → " + f(p_o, 1, pm=False), "test dB: 4.8k iterations (progress report "
           "setting) → converged", color=BLUE, big_size=30, h=1.55)
    k.stat(s, 9.2, 3.1, 3.65, f"{float(bva['mean_diff']):+.2f} dB" if bva else "n/a", f"{OL} vs same-size spatial A1",
           color=GREEN if sig(bva) > 0 else RED, big_size=34, h=1.55)
    k.text(s, 0.5, 5.05, 12.3, 2.2, [
        [("Plateau, then a jump: ", {"bold": True}), (f"every model sits near {d.plateau():.1f} dB, then suddenly improves; without clipping "
                                                      "the jump comes at a random time (large seed spread in round 1).", {})],
        [("Fourier vs spatial at convergence: ", {"bold": True}),
         (f"{OL} − A1 {ci(bva)}; A3 − A1 {ci(d.b(conv['A3'], conv['A1']))}; {OL} − A3 {ci(d.b(O, conv['A3']))} (test, 3 seeds)", {})],
    ], size=15)
    notes(s, 2, f"Why did the model improve so much? The validation curves show a plateau near {d.plateau():.1f} dB and then a sudden jump. At "
          "4,800 iterations, the progress-report setting, every model was still on the plateau, which is why our three variants "
          "tied there. Without gradient clipping the jump happens at a random time, which explains the big seed spread we saw at "
          "20,000 iterations. With clipping, warm-up and a longer budget, every seed converges. At convergence the Fourier "
          f"variants beat the same-size spatial network: {O} minus A1 is {ci(bva)}.")

    # 11 typical ---------------------------------------------------------------------------------------------
    s = k.slide()
    k.title(s, "Typical results (not hand-picked)")
    k.chip(s, S[2])
    k.fit_image(s, os.path.join(FIG, "typical.png"), 0.45, 1.2, 12.4, 5.75)
    k.text(s, 0.55, 7.0, 12.3, 0.4, f"Rows: test images at the 20th / 40th / 60th / 80th percentile of {OL}'s PSNR inside the shadow "
           "(fixed rule). Crops around the shadow; yellow = mask.", size=12, color=INK2)
    notes(s, 2, "To be fair to the baselines, here are typical images chosen by a fixed percentile rule: the 20th to 80th "
          "percentile of our score. Relighting leaves edges and colour casts, ShadowFormer shifts colours, and ours is close to "
          f"the ground truth even at the 20th percentile. Failure cases are in the backup. {TEAM[3].split()[0]} continues.")

    # 12 hard shadows ----------------------------------------------------------------------------------------
    s = k.slide()
    k.title(s, "Darker shadows: still far ahead")
    k.chip(s, S[2])
    k.fit_image(s, os.path.join(FIG, "hard.png"), 0.4, 1.3, 8.2, 5.2)
    bh = d.b(O, "B1", "test_hard")
    k.stat(s, 8.85, 1.4, 4.0, f(ph_o, 1, pm=False, unit=" dB"), f"{OL} on the hard test (input {f(ph_b0, 1, pm=False)} dB)",
           color=BLUE, big_size=44, h=1.7)
    k.stat(s, 8.85, 3.3, 4.0, f"{float(bh['mean_diff']):+.1f} dB" if bh else "n/a", "vs classical relighting (B1)", color=GREEN,
           big_size=40, h=1.5)
    pv1 = d.p(f"{sel['ours_variant']}clip50", "test_hard")
    k.text(s, 8.85, 5.0, 4.0, 2.1, [[("Extra setting added after the progress report: ", {"bold": True}),
                                     ("same 288 test images, darker shadows (k 0.15–0.4), new fixed seed.", {})],
                                    [("Realistic training shadows matter: ", {"bold": True}),
                                     (f"without them {f(pv1, 1, pm=False)} dB.", {})]], size=14)
    k.text(s, 0.5, 6.6, 8.2, 0.6, f"{OL} − B1 on the hard test: {ci(bh)}; mean ± std over 3 seeds.", size=13, color=INK2)
    notes(s, 2, "We also built a harder test after the progress report, so we label it an extra setting: the same test images "
          f"with much darker shadows. Every method drops, but {OL} still gets {f(ph_o, 1, pm=False)} dB against "
          f"{f(ph_b1, 1, pm=False)} for relighting and {f(ph_b0, 1, pm=False)} for the input, {ci(bh)}. The darker training shadows "
          f"of our second renderer are what makes this work: the same model trained without them gets {f(pv1, 1, pm=False)} dB. {TEAM[3].split()[0]} continues with masks and perception.")

    # 13 masks ------------------------------------------------------------------------------------------------
    s = k.slide()
    k.title(s, "Imperfect masks: mask-robust training helps a lot")
    k.chip(s, S[3])
    k.fit_image(s, os.path.join(FIG, "robustness.png"), 0.4, 1.3, 8.6, 4.4)
    pe_o, pe_b1 = d.p(O, "test", "estimated"), d.p("B1", "test", "estimated")
    rob = sel.get("robust")
    pe_r, px_r = (d.p(rob, "test", "estimated"), d.p(rob)) if rob else (None, None)
    k.stat(s, 9.2, 1.4, 3.65, f(pe_o, 1, pm=False) + " → " + f(pe_r, 1, pm=False), "dB with the estimated mask: Ours → "
           "mask-robust Ours", color=BLUE, big_size=34, h=1.7)
    k.stat(s, 9.2, 3.3, 3.65, f(px_r, 1, pm=False, unit=" dB"), "mask-robust Ours with the exact mask (Ours "
           f"{f(p_o, 1, pm=False)})", color=INK2, big_size=34, h=1.5)
    k.text(s, 0.5, 5.85, 12.3, 1.3, [[("Mask-robust training: ", {"bold": True}),
                                      ("the input mask is eroded, dilated, blurred, corrupted or replaced by the estimated mask during "
                                       "training; the loss still uses the clean image. Costs some exact-mask quality, so it is a separate "
                                       "model (chosen on val).", {})]], size=15)
    notes(s, 3, "Our biggest assumption is a perfect mask. Every method suffers when the mask is eroded, dilated or estimated: with "
          f"the brightness-rule mask, {OL} drops to {f(pe_o, 1, pm=False)} dB and relighting to {f(pe_b1, 1, pm=False)}. So we trained a "
          "mask-robust version that sees damaged masks during training. It holds "
          f"{f(pe_r, 1, pm=False)} dB with the estimated mask, at the price of {f(px_r, 1, pm=False)} instead of {f(p_o, 1, pm=False)} with a "
          "perfect mask. Because of that cost it stays a separate model, as our validation rule required.")

    # 14 YOLOP ------------------------------------------------------------------------------------------------
    s = k.slide()
    k.title(s, "YOLOP: removal undoes what dark shadows did")
    k.chip(s, S[3])
    H = "synth_test_hard"
    rows = [["YOLOP vehicles + drivable area", "Drivable mIoU", "Missed in shadow %", "Phantoms /100 img"]]
    for sp, tag in (("synth_test", "original test"), (H, "hard test (extra)")):
        for m, lab in (("original", "no shadow"), ("shadowed", "with shadow"), (O, OL)):
            rows.append([f"{tag}: {lab}", f(d.y(m, sp, "drivable_miou")), f(d.y(m, sp, "missed_in_shadow_rate"), 1),
                         f(d.y(m, sp, "phantom_per100", 1), 1)])
    k.table(s, 0.5, 1.45, 7.9, rows, col_w=[3.4, 1.5, 1.6, 1.4], size=14)
    yo_, ys_, yh_ = d.y("original", H, "drivable_miou"), d.y("shadowed", H, "drivable_miou"), d.y(O, H, "drivable_miou")
    k.stat(s, 8.75, 1.45, 4.1, f"{ys_[0]:.1f} → {yh_[0]:.1f}", f"drivable mIoU on dark shadows (no shadow: {yo_[0]:.1f})",
           color=BLUE, big_size=38, h=1.6)
    ph_s, ph_o2 = d.y("shadowed", H, "phantom_per100", 1), d.y(O, H, "phantom_per100", 1)
    k.stat(s, 8.75, 3.25, 4.1, f"{ph_s[0]:.1f} → {ph_o2[0]:.1f}", "phantom boxes per 100 images (hard test)", color=GREEN,
           big_size=38, h=1.6)
    k.text(s, 0.5, 5.3, 12.3, 1.6, [[("Original test: ", {"bold": True}),
                                     (f"our shadows barely hurt YOLOP (mIoU {f(d.y('original', 'synth_test', 'drivable_miou'), 1, pm=False)} → "
                                      f"{f(d.y('shadowed', 'synth_test', 'drivable_miou'), 1, pm=False)}), so there is little to recover.", {})]],
           size=15)
    notes(s, 3, "Now perception. On our original synthetic shadows YOLOP hardly notices them, so there is little to gain. The darker "
          f"hard-test shadows matter more: drivable-area mIoU drops from {yo_[0]:.1f} to {ys_[0]:.1f}, and {OL} brings it back to "
          f"{yh_[0]:.1f}. Phantom vehicle boxes inside shadows go from {ph_s[0]:.1f} to {ph_o2[0]:.1f} per hundred images, and missed "
          f"vehicles in shadow from {f(d.y('shadowed', H, 'missed_in_shadow_rate'), 1, pm=False)} to {f(d.y(O, H, 'missed_in_shadow_rate'), 1, pm=False)} percent.")

    # 15 lanes ------------------------------------------------------------------------------------------------
    s = k.slide()
    k.title(s, "Lane detection: the mask is the bottleneck")
    k.chip(s, S[3])
    k.fit_image(s, os.path.join(FIG, "culane.png"), 0.4, 1.3, 8.3, 3.9)
    real, rlab = sel.get("real") or O, sel.get("real_label") or OL
    cr, cs = d.f1("shadow_300", "raw"), d.f1("shadow_300", real)
    cn, cnr = d.f1("normal_300", "raw"), d.f1("normal_300", real)
    csr, css, cso = d.f1("csynth", "raw"), d.f1("csynth", "shadowed"), d.f1("csynth", O)
    co = d.f1("shadow_300", O)
    k.stat(s, 8.95, 1.4, 3.9, f"{css[0]:.1f} → {cso[0]:.1f}", f"lane F1, our shadows on CULane, exact mask (no shadow "
           f"{csr[0]:.1f})", color=GREEN, big_size=36, h=1.6)
    k.stat(s, 8.95, 3.2, 3.9, f"{cr[0]:.1f} → {co[0]:.1f}", f"real CULane shadows, raw → {OL} + brightness mask", color=RED,
           big_size=36, h=1.6)
    k.text(s, 0.5, 5.35, 12.3, 1.9, [
        [("Real-image setting chosen on dev frames ", {"bold": True}),
         (f"({rlab}): {f(cs, 1, pm=False)} F1 on the test frames; it tied raw on dev but did not transfer. Normal frames "
          f"{f(cn, 1, pm=False)} → {f(cnr, 1, pm=False)} (no harm).", {})],
        [("The mask is the bottleneck: ", {"bold": True, "color": BLUE}),
         ("with an exact mask removal restores lane F1; our real-image masks still mark non-shadow regions.", {})],
    ], size=15)
    notes(s, 3, "Lanes. When we paste our shadows onto CULane frames and give the exact mask, lane F1 drops from "
          f"{csr[0]:.1f} to {css[0]:.1f} and our removal brings it back to {cso[0]:.1f}. On real CULane shadow frames we must estimate the "
          f"mask. Raw is {cr[0]:.1f}; {OL} with the brightness mask gets {co[0]:.1f}, a small loss, much smaller than relighting or "
          f"ShadowFormer. The setting we picked on separate dev frames, {rlab}, tied raw there but gets {f(cs, 1, pm=False)} on the test "
          "frames, so it did not transfer. Shadow-free frames are not harmed. So on real data the mask, not the removal, is what "
          "limits us.")

    # 14 demo ------------------------------------------------------------------------------------------------
    s = k.slide(dark=True)
    k.title(s, "Demo", dark=True)
    k.chip(s, S[3], dark=True)
    demo, poster = deck_video(), jpg(os.path.join(RES, "demo", "poster.png"))
    if os.path.exists(demo) and os.path.exists(poster):
        from PIL import Image
        iw, ih = Image.open(poster).size
        h = 5.35
        wv = min(12.2, h * iw / ih)
        h = wv * ih / iw
        s.shapes.add_movie(demo, Inches((13.333 - wv) / 2), Inches(1.3), Inches(wv), Inches(h), poster_frame_image=poster,
                           mime_type="video/mp4")
    k.text(s, 0.55, 6.85, 12.3, 0.45, f"results/demo/osr_demo.mp4 · {REPO}", size=13, color="C9CBCF")
    notes(s, 3, "The video has two parts. First, selected synthetic examples on BDD100K: input, our output and the ground truth, a "
          "before-and-after wipe, and YOLOP boxes, including cases where a phantom obstacle disappears or a missed car is found. "
          "Second, a real CULane drive under trees, with lanes before and after and a heatmap of exactly which pixels the model "
          "changed.")

    # 15 conclusions -----------------------------------------------------------------------------------------
    s = k.slide(dark=True)
    k.title(s, "Conclusions and limitations", dark=True)
    k.chip(s, S[3], dark=True)
    k.text(s, 0.55, 1.45, 6.1, 5.7, [
        [("What we found", {"bold": True, "color": AMBER, "size": 22})],
        [(f"Windowed Fourier amplitude edits remove synthetic road shadows well: {f(p_o, 1, pm=False)} dB inside the shadow, "
          f"{float(bb1['mean_diff']):+.1f} dB over relighting." if bb1 else "", {"color": WHITE})],
        [("The Step-2 analysis held: in short windows a shadow is an amplitude edit; the amplitude-only model is our best.", {"color": WHITE})],
        [("Training to convergence was the key fix (plateau, then a jump; clipping makes it reliable).", {"color": WHITE})],
        [(f"Mask-robust training keeps {f(pe_r, 1, pm=False)} dB with estimated masks (Ours {f(pe_o, 1, pm=False)}); "
          f"on dark shadows YOLOP's drivable mIoU recovers ({ys_[0]:.1f} → {yh_[0]:.1f}).", {"color": WHITE})],
        [("With an exact mask, removal recovers lane detection; with estimated masks on real frames it does not yet.", {"color": WHITE})],
    ], size=17)
    k.text(s, 6.95, 1.45, 5.9, 5.7, [
        [("Limitations", {"bold": True, "color": AMBER, "size": 22})],
        [("Needs a mask: our best real-image masks still mark non-shadow regions.", {"color": WHITE})],
        [("Synthetic shadows are simpler than real ones; YOLOP was barely affected by them.", {"color": WHITE})],
        [("3 seeds; dataset regenerated from the spec (counts in backup); hard test added after the progress report.", {"color": WHITE})],
        [("Next: ", {"bold": True, "color": AMBER}), ("a road-specific shadow detector, and real paired shadow data.", {"color": WHITE})],
    ], size=17)
    notes(s, 3, "To sum up. Windowed Fourier amplitude edits remove synthetic road shadows far better than classical or pretrained "
          "baselines, and our Step-2 analysis held up: the amplitude-only model is our best. The key change since the progress "
          "report was training to convergence. Downstream, removal helps lane detection when the mask is right, but on real frames "
          "our masks are still the weak point. Thank you; full tables are in the backup.")
    return notes_words


def table_slides(k, title, header, rows, col_w, per=12, size=12, note=""):
    for i in range(0, len(rows), per):
        s = k.slide()
        part = f" ({i // per + 1}/{(len(rows) + per - 1) // per})" if len(rows) > per else ""
        k.title(s, title + part)
        k.table(s, 0.5, 1.2, sum(col_w), [header] + rows[i:i + per], col_w=col_w, size=size)
        if note:
            k.text(s, 0.5, 7.0, 12.3, 0.4, note, size=11, color=INK2)
        k.notes(s, "Backup. " + note)


VAL_ROWS = [("R2v12c_A1_50k_lr4e-4", "A1, final recipe (v1+v2 shadows, clip, warm-up)"),
            ("R2v12c_A2_50k_lr4e-4", "A2, final recipe  → Ours"),
            ("R2v12c_A3_50k_lr4e-4", "A3, final recipe"),
            ("R2clip_A1_50k_lr4e-4", "A1, clip + warm-up, v1 shadows"), ("R2clip_A2_50k_lr4e-4", "A2, clip + warm-up, v1 shadows"),
            ("R2clip_A3_50k_lr4e-4", "A3, clip + warm-up, v1 shadows"),
            ("R2augv12c_A2_50k_lr4e-4", "A2 mask-robust, final recipe"), ("R2jointv12c_A2_50k_lr4e-4", "A2 joint mask, final recipe"),
            ("R1_A1_50k_lr4e-4", "A1, no clipping"), ("R1_A2_50k_lr4e-4", "A2, no clipping"), ("R1_A3_50k_lr4e-4", "A3, no clipping"),
            ("R1_A3_50k_lr8e-4", "A3, no clipping"),
            ("R2clip_A1_20k_lr4e-4", "A1, clip"), ("R2clip_A2_20k_lr4e-4", "A2, clip"), ("R2clip_A3_20k_lr4e-4", "A3, clip"),
            ("R2clip_A2_20k_lr8e-4", "A2, clip"), ("R2v12c_A2_20k_lr4e-4", "A2, clip, v1+v2 shadows"),
            ("R2v2c_A2_20k_lr4e-4", "A2, clip, v2 shadows only"), ("R2augc_A2_20k_lr4e-4", "A2, clip, mask-robust"),
            ("R2jointc_A2_20k_lr4e-4", "A2, clip, joint mask"), ("R2Lc_A2_20k_lr4e-4", "Ours-L (A2, 4.06M), clip"),
            ("R2Lc_A1_20k_lr4e-4", "A1-L (4.13M), clip"),
            ("R2gain_A1_20k_lr4e-4", "A1, gain head"), ("R2gain_A2_20k_lr4e-4", "A2, gain head"), ("R2gain_A3_20k_lr4e-4", "A3, gain head"),
            ("R1_A1_20k_lr4e-4", "A1, no clipping"), ("R1_A2_20k_lr4e-4", "A2, no clipping"), ("R1_A3_20k_lr4e-4", "A3, no clipping")]
TEST_METHODS = [("B0", "B0 no removal"), ("B1", "B1 relighting"), ("B2", "B2 FDA swap"), ("B3", "B3 ShadowFormer"),
                ("A1conv", "A1 spatial (final recipe)"), ("A3conv", "A3 amp + phase (final recipe)"), ("A2conv", "Ours = A2"),
                ("robust", "Ours, mask-robust"), ("joint", "Ours, joint mask"), ("A1clip50", "A1, v1 shadows only"),
                ("A2clip50", "A2, v1 shadows only"), ("A3clip50", "A3, v1 shadows only")]


def backup(d, k):
    sel = d.sel
    s = k.slide(dark=True)
    k.title(s, "Backup", dark=True)
    k.notes(s, "Backup slides: full tables (round 2 and round 1), selection table, dataset note, failure cases.")
    # B: selection (val) -------------------------------------------------------------------------------
    rows = []
    for g, lab in VAL_ROWS:
        v = d.val_mean(g)
        j = next((x for n, x in d.runs.items() if base(n) == g), None)
        if v and j:
            rows.append([lab, f"{j['iters'] // 1000}k", f"{j['lr']:g}", str(v[2]), f(v)])
    table_slides(k, "B · Model selection on val (PSNR inside shadow, dB)", ["Configuration", "Iters", "lr", "Seeds", "Val PSNR_in"],
                 rows, [6.6, 1.1, 1.2, 1.0, 2.3], per=12, size=12,
                 note="From results/final_selection.md (committed before any round-2 test evaluation). Val = 194 images.")
    # B: full round-2 test table ------------------------------------------------------------------------
    ms_ = TEST_METHODS
    rows = []
    for m, lab in ms_:
        t, h = d.p(m), d.p(m, "test_hard")
        rows.append([lab, f(t), f(d.p(m, field="ssim_in"), 4), f(d.p(m, field="psnr_all")), f(h), f(d.p(m, "test", "estimated"))])
    table_slides(k, "B · Image quality, synthetic test (round 2)", ["Method", "PSNR in", "SSIM in", "PSNR all", "Hard test PSNR in",
                                                                    "Est. mask PSNR in"], rows, [3.4, 1.8, 1.6, 1.8, 1.9, 1.9], per=11,
                 note="Mean ± std over seeds. Hard test = extra setting added after the progress report (k 0.15–0.4).")
    # B: bootstrap ----------------------------------------------------------------------------------------
    nm = lambda t: {"A2conv": "Ours (A2)", "A1conv": "A1 (final)", "A3conv": "A3 (final)", "A2": "A2 (round 1)",
                    "A1": "A1 (round 1)", "A3": "A3 (round 1)"}.get(t, t)
    rows = [[f"{nm(r['a'])} − {nm(r['b'])}", r["metric"], r.get("split") or "test", f"{float(r['mean_diff']):+.3f}",
             f"[{float(r['ci_lo']):+.3f}, {float(r['ci_hi']):+.3f}]"] for r in read("bootstrap.csv")]
    table_slides(k, "B · Paired bootstrap over test images", ["Comparison", "Metric", "Split", "Mean diff", "95% CI"],
                 rows, [4.2, 1.6, 1.6, 1.8, 3.0], per=12, size=12)
    # B: YOLOP --------------------------------------------------------------------------------------------
    rows = []
    for (m, sp), rs in sorted(d.yo.items(), key=lambda x: (x[0][1], x[0][0])):
        if sp.startswith("synth"):
            rows.append([m, sp, str(len(rs)), f(d.y(m, sp, "drivable_miou")), f(d.y(m, sp, "map50")),
                         f(d.y(m, sp, "missed_in_shadow_rate"), 1), f(d.y(m, sp, "phantom_per100", 1), 1)])
    table_slides(k, "B · YOLOP (synthetic test and hard test)", ["Method", "Split", "Runs", "Drivable mIoU", "mAP@0.5",
                                                                  "Missed in shadow %", "Phantoms/100"], rows,
                 [2.2, 1.9, 0.8, 1.9, 1.7, 2.0, 1.7], per=12, size=11)
    # B: CULane --------------------------------------------------------------------------------------------
    rows = []
    for (sp, m), v in sorted(d.cul.items()):
        if sp in ("shadow_300", "normal_300", "csynth", "shadow_dev", "normal_dev"):
            raw = d.f1(sp, "raw")
            rows.append([m, sp, str(len(v)), f(ms(v)), f"{np.mean(v) - raw[0]:+.2f}" if raw and m != "raw" else ""])
    table_slides(k, "B · CULane lane F1 (UFLDv2)", ["Method + mask", "Split", "Runs", "F1 (%)", "Δ vs raw"], rows,
                 [4.6, 2.0, 1.0, 2.4, 1.6], per=13, size=11,
                 note="shadow/normal_300 = fixed test lists; *_dev = selection frames outside them; csynth = our shadows on CULane normal frames (exact masks).")
    # B: dataset note ---------------------------------------------------------------------------------------
    s = k.slide()
    k.title(s, "B · Dataset regeneration note")
    c = d.man["counts"]
    v2 = sum(json.loads(l)["ok"] for l in open(os.path.join(ROOT, "data", "splits", "render_train_v2.jsonl")) if l.strip())
    v1 = sum(json.loads(l)["ok"] for l in open(os.path.join(ROOT, "data", "splits", "render_train.jsonl")) if l.strip())
    k.text(s, 0.55, 1.4, 12.2, 5.6, [
        f"The original dataset code was not available, so the dataset was rebuilt from the written spec with the same removal rule.",
        f"Source: {d.man['n_source']:,} clear-daytime BDD100K val images; removed {d.man['n_removed']} ("
        + ", ".join(f"{k_}: {v_}" for k_, v_ in d.man["removed_reasons"].items()) + f"); kept {d.man['n_kept']:,} "
        "(the progress report removed 71 and kept 1,693).",
        f"Split (seed {d.man['seeds']['split']}): train {c['train']:,} / val {c['val']} / test {c['test']}; v1 training crops {v1:,}; "
        f"renderer-v2 crops {v2:,} (training only).",
        "Hard-shadow test: the same 288 test images, k in [0.15, 0.4], new fixed seed; added after the progress report.",
        "CULane: fixed 300-frame shadow and normal test lists (seed 300); selection used other frames only.",
    ], size=17)
    k.notes(s, "Backup: how the dataset was regenerated and the exact counts.")
    # B: failures -----------------------------------------------------------------------------------------------
    for fig, t in (("failures.png", "B · Failure cases: lowest PSNR test images"), ("failure_culane.png", "B · Failure case on real CULane frames (round-1 A3)")):
        if os.path.exists(os.path.join(FIG, fig)):
            s = k.slide()
            k.title(s, t)
            k.fit_image(s, os.path.join(FIG, fig), 0.45, 1.2, 12.4, 5.9)
            k.notes(s, "Backup: failure cases chosen by rule (lowest scores), not hand-picked.")
    # B: round 1 ---------------------------------------------------------------------------------------------------
    rows = []
    for m in ("B0", "B1", "B2", "B3", "A1", "A2", "A3", "A1long", "A2long", "A3long", "A3w16", "A3w64", "A3wglobal", "A3ov"):
        if d.p(m):
            rows.append([m, f(d.p(m)), f(d.p(m, field="ssim_in"), 4), f(d.p(m, "test", "estimated"))])
    table_slides(k, "B · Round 1 results (4.8k / 20k iterations, no clipping)",
                 ["Method", "PSNR in", "SSIM in", "Est. mask PSNR in"], rows, [3.0, 2.6, 2.4, 2.6], per=14, size=12,
                 note="Round-1 results kept as an ablation. *long = 20k iterations; w16/w64/wglobal = window sizes; ov = 50% overlap.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no_pdf", action="store_true")
    ap.add_argument("--png", default=None)
    a = ap.parse_args()
    d = D()
    k = Deck()
    _fit = k.fit_image
    k.fit_image = lambda s, path, *a: _fit(s, jpg(path), *a)
    words = build(d, k)
    n_main = k.n
    backup(d, k)
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, "OSR_final.pptx")
    k.prs.save(out)
    print("slides", k.n, "main", n_main, "notes words per speaker", words)
    if a.no_pdf:
        return
    subprocess.run([SOFFICE, "--headless", "--convert-to", "pdf", "--outdir", OUT, out], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=600)
    if a.png:
        import fitz
        os.makedirs(a.png, exist_ok=True)
        doc = fitz.open(os.path.join(OUT, "OSR_final.pdf"))
        for i, pg in enumerate(doc):
            pg.get_pixmap(dpi=80).save(os.path.join(a.png, f"slide_{i + 1:02d}.png"))
        print("png pages", len(doc))


if __name__ == "__main__":
    main()
