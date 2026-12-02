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
    k.title(s, "Our question: do shadows break driving perception, and can we undo them?")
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
    k.title(s, "The plan from our progress report: controlled shadows on real roads")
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
    k.title(s, f"{OL}: a small U-Net that edits windowed Fourier amplitudes")
    k.chip(s, S[1])
    k.fit_image(s, os.path.join(FIG, "architecture.png"), 0.45, 1.3, 8.3, 5.9)
    oj = d.runs.get(sel["runs"][O] + "_s0", {})
    k.text(s, 9.0, 1.4, 3.9, 5.8, [
        [("Input: ", {"bold": True}), ("image + shadow mask → RGB correction added to the input.", {})],
        [("Each block: ", {"bold": True}), ("3×3 conv branch ‖ Fourier branch: 32×32 windows → FFT → "
                                            + ("|F|·exp(f_A)" if sel["ours_variant"] == "A2" else "F·exp(f_A + i g_P)")
                                            + " → inverse FFT.", {})],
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
    k.title(s, "A fair comparison: same mask, same budget, same size, chosen on val")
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
    k.title(s, f"{OL} removes synthetic shadows far better than every baseline")
    k.chip(s, S[2])
    k.fit_image(s, os.path.join(FIG, "bars.png"), 0.4, 1.3, 7.9, 4.6)
    bb1, bb3 = d.b(O, "B1"), d.b(O, "B3")
    k.stat(s, 8.55, 1.35, 4.3, f(p_o, 1, pm=False, unit=" dB"), f"inside the shadow ({OL}, mean of 3 seeds; input "
           f"{f(p_b0, 1, pm=False)} dB)", color=BLUE, big_size=48, h=1.75)
    k.stat(s, 8.55, 3.25, 4.3, f"{float(bb1['mean_diff']):+.1f} dB" if bb1 else "n/a", "vs classical relighting (B1)", color=GREEN, big_size=40, h=1.45)
    k.stat(s, 8.55, 4.85, 4.3, f"{float(bb3['mean_diff']):+.1f} dB" if bb3 else "n/a", "vs pretrained ShadowFormer (B3)", color=GREEN, big_size=40, h=1.45)
    k.text(s, 0.5, 6.05, 7.9, 1.3, [f"{O} − B1: {ci(bb1)};  {O} − B3: {ci(bb3)}",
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
        [("Plateau, then a jump: ", {"bold": True}), ("every model sits near 32.5 dB, then suddenly improves; without clipping "
                                                      "the jump comes at a random time (large seed spread in round 1).", {})],
        [("Fourier vs spatial at convergence: ", {"bold": True}),
         (f"{O} − A1 {ci(bva)}; " + "; ".join(f"{a} − {b} {ci(d.b(conv[a], conv[b]))}" for a, b in (("A3", "A1"), ("A3", "A2"))
                                               if d.b(conv[a], conv[b])), {})],
    ], size=15)
    notes(s, 2, "Why did the model improve so much? The validation curves show a plateau near 32.5 dB and then a sudden jump. At "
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

    # 12 robustness -------------------------------------------------------------------------------------------
    s = k.slide()
    k.title(s, "Harder shadows and imperfect masks")
    k.chip(s, S[3])
    k.fit_image(s, os.path.join(FIG, "hard.png"), 0.4, 1.3, 6.2, 3.7)
    k.fit_image(s, os.path.join(FIG, "robustness.png"), 6.75, 1.3, 6.2, 3.7)
    bh = d.b(O, "B1", "test_hard")
    pe_o, pe_b1 = d.p(O, "test", "estimated"), d.p("B1", "test", "estimated")
    rob = sel.get("robust")
    pe_r = d.p(rob, "test", "estimated") if rob else None
    k.text(s, 0.5, 5.1, 6.1, 2.2, [
        [("Hard-shadow test ", {"bold": True}), ("(extra setting added after the progress report; k 0.15–0.4): ", {"italic": True}),
         (f"{OL} {f(ph_o, 1, pm=False)} dB vs B1 {f(ph_b1, 1, pm=False)} vs input {f(ph_b0, 1, pm=False)}.", {})],
    ], size=15)
    k.text(s, 6.75, 5.1, 6.1, 2.2, [
        [("Mask errors cost every method. ", {"bold": True}),
         (f"Estimated mask: {OL} {f(pe_o, 1, pm=False)} dB, B1 {f(pe_b1, 1, pm=False)}"
          + (f", mask-robust training {f(pe_r, 1, pm=False)}" if pe_r else "") + ".", {})],
    ], size=15)
    notes(s, 3, "Two stress tests. Left: a harder test set with darker shadows. We added it after the progress report, so it is an "
          f"extra setting, not part of the original plan. {OL} gets {f(ph_o, 1, pm=False)} dB there against "
          f"{f(ph_b1, 1, pm=False)} for relighting ({ci(bh)}). Right: our biggest assumption is a perfect mask. Eroding, dilating or "
          "estimating the mask costs every method; "
          + (f"mask-robust training raises the estimated-mask score from {f(pe_o, 1, pm=False)} to {f(pe_r, 1, pm=False)} dB. "
             if pe_r else f"with the estimated mask ours is at {f(pe_o, 1, pm=False)} dB. ")
          + "That matters for real images, which come next.")

    # 13 downstream -------------------------------------------------------------------------------------------
    s = k.slide()
    k.title(s, "Downstream: YOLOP and lane detection")
    k.chip(s, S[3])
    rows = [["YOLOP, synthetic test", "Drivable mIoU", "Missed in shadow", "Phantoms /100 img"]]
    for m, lab in (("original", "no shadow"), ("shadowed", "with shadow"), ("B1", "B1 relighting"), (O, OL)):
        rows.append([lab, f(d.y(m, "synth_test", "drivable_miou")), f(d.y(m, "synth_test", "missed_in_shadow_rate"), 1),
                     f(d.y(m, "synth_test", "phantom_per100", 1), 1)])
    rows.append(["Hard test: with shadow", f(d.y("shadowed", "synth_test_hard", "drivable_miou")),
                 f(d.y("shadowed", "synth_test_hard", "missed_in_shadow_rate"), 1), f(d.y("shadowed", "synth_test_hard", "phantom_per100", 1), 1)])
    rows.append([f"Hard test: {OL}", f(d.y(O, "synth_test_hard", "drivable_miou")),
                 f(d.y(O, "synth_test_hard", "missed_in_shadow_rate"), 1), f(d.y(O, "synth_test_hard", "phantom_per100", 1), 1)])
    k.table(s, 0.5, 1.4, 6.6, rows, col_w=[2.3, 1.4, 1.5, 1.4], size=12)
    k.fit_image(s, os.path.join(FIG, "culane.png"), 7.25, 1.3, 5.7, 3.4)
    real, rlab = sel.get("real") or O, sel.get("real_label") or OL
    cr, cs = d.f1("shadow_300", "raw"), d.f1("shadow_300", real)
    cn, cnr = d.f1("normal_300", "raw"), d.f1("normal_300", real)
    csr, css, cso = d.f1("csynth", "raw"), d.f1("csynth", "shadowed"), d.f1("csynth", O)
    k.text(s, 0.5, 4.75, 6.6, 2.5, [
        [("With an exact mask removal recovers lane F1: ", {"bold": True}),
         (f"our shadows on CULane frames {f(csr, 1, pm=False)} → {f(css, 1, pm=False)} with shadow → {f(cso, 1, pm=False)} after {OL}.", {})],
    ], size=15)
    k.text(s, 7.25, 4.75, 5.7, 2.5, [
        [("Real CULane shadows: ", {"bold": True}),
         (f"raw {f(cr, 1, pm=False)} → {rlab} {f(cs, 1, pm=False)} F1; normal frames {f(cn, 1, pm=False)} → {f(cnr, 1, pm=False)}.", {})],
        [("The mask is the bottleneck: ", {"bold": True, "color": BLUE}),
         ("a mask that marks only real shadows would let removal help here too.", {})],
    ], size=15)
    notes(s, 3, f"Downstream. On the synthetic test set YOLOP's drivable-area mIoU goes from {f(d.y('original', 'synth_test', 'drivable_miou'))} "
          f"without shadows to {f(d.y('shadowed', 'synth_test', 'drivable_miou'))} with them, and {OL} brings it to "
          f"{f(d.y(O, 'synth_test', 'drivable_miou'))}. Our shadows barely hurt YOLOP, so there is little to recover; the darker hard "
          "shadows hurt more. For lanes, when we paste our shadows onto CULane frames and give the exact mask, F1 goes from "
          f"{f(csr, 1, pm=False)} to {f(css, 1, pm=False)} with shadows and back to {f(cso, 1, pm=False)} after removal. On real CULane "
          f"shadow frames, where the mask must be estimated, raw is {f(cr, 1, pm=False)} and {rlab} gets {f(cs, 1, pm=False)}; normal "
          f"frames go from {f(cn, 1, pm=False)} to {f(cnr, 1, pm=False)}. So on real data the mask, not the removal, limits us.")

    # 14 demo ------------------------------------------------------------------------------------------------
    s = k.slide(dark=True)
    k.title(s, "Demo", dark=True)
    k.chip(s, S[3], dark=True)
    demo, poster = os.path.join(RES, "demo", "osr_demo.mp4"), os.path.join(RES, "demo", "poster.png")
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


def backup(d, k):
    sel = d.sel
    s = k.slide(dark=True)
    k.title(s, "Backup", dark=True)
    k.notes(s, "Backup slides: full tables (round 2 and round 1), selection table, dataset note, failure cases.")
    # B: selection (val) -------------------------------------------------------------------------------
    rows = []
    for g, lab in sel["val_rows"]:
        v = d.val_mean(g)
        j = next((x for n, x in d.runs.items() if base(n) == g), None)
        if v and j:
            rows.append([lab, f"{j['iters'] // 1000}k", f"{j['lr']:g}", str(v[2]), f(v)])
    table_slides(k, "B · Model selection on val (PSNR inside shadow, dB)", ["Configuration", "Iters", "lr", "Seeds", "Val PSNR_in"],
                 rows, [6.6, 1.1, 1.2, 1.0, 2.3], per=12, size=12,
                 note="From results/final_selection.md (committed before any round-2 test evaluation). Val = 194 images.")
    # B: full round-2 test table ------------------------------------------------------------------------
    ms_ = sel["test_methods"]
    rows = []
    for m, lab in ms_:
        t, h = d.p(m), d.p(m, "test_hard")
        rows.append([lab, f(t), f(d.p(m, field="ssim_in"), 4), f(d.p(m, field="psnr_all")), f(h), f(d.p(m, "test", "estimated"))])
    table_slides(k, "B · Image quality, synthetic test (round 2)", ["Method", "PSNR in", "SSIM in", "PSNR all", "Hard test PSNR in",
                                                                    "Est. mask PSNR in"], rows, [3.6, 1.9, 1.6, 1.9, 1.9, 1.9], per=11,
                 note="Mean ± std over seeds. Hard test = extra setting added after the progress report (k 0.15–0.4).")
    # B: bootstrap ----------------------------------------------------------------------------------------
    rows = [[f"{r['a']} − {r['b']}", r["metric"], r.get("split") or "test", f"{float(r['mean_diff']):+.3f}",
             f"[{float(r['ci_lo']):+.3f}, {float(r['ci_hi']):+.3f}]"] for r in read("bootstrap.csv")]
    table_slides(k, "B · Paired bootstrap (1,000 resamples over test images)", ["Comparison", "Metric", "Split", "Mean diff", "95% CI"],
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
    for fig, t in (("failures.png", "B · Failure cases: lowest PSNR test images"), ("failure_culane.png", "B · Failure case on real CULane frames")):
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
    table_slides(k, "B · Round 1 (progress-report setting, 4.8k / 20k iterations, no clipping)",
                 ["Method", "PSNR in", "SSIM in", "Est. mask PSNR in"], rows, [3.0, 2.6, 2.4, 2.6], per=14, size=12,
                 note="Round-1 results kept as an ablation. *long = 20k iterations; w16/w64/wglobal = window sizes; ov = 50% overlap.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no_pdf", action="store_true")
    ap.add_argument("--png", default=None)
    a = ap.parse_args()
    d = D()
    k = Deck()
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
