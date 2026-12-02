"""Demo video v2 (R10): results/demo/osr_demo.mp4, 1920x1080, 24 fps, H.264 (~45 s).

1. Title card (4 s).
2. Part 1, synthetic shadows on BDD100K test images ("Selected examples"): three panels
   (input with shadow | after our removal | ground truth) with the shadow outlined and zoomed insets,
   then a before/after wipe with YOLOP vehicle boxes. Selection rule (fixed, stated on screen and in
   the deck notes): the 3 images (original or hard-shadow test; hard ones labelled as the extra setting) where
   YOLOP's shadow errors (missed vehicles in shadow + phantom boxes) drop the most from input to our output
   (ties: larger PSNR_in gain), then the 2 original-test images with the largest PSNR_in gain among shadows
   covering >= 5% of the frame.
3. Part 2, real CULane shadows: sequence driver_100_30frame/05251520_0434.MP4 (the test video with the
   most frames in the official shadow split; every 4th of its 180 frames, 1 s apart): input | our output
   with UFLDv2 lanes (green = matches ground truth, red = false), plus a heatmap of what the model changed.
4. End card (2 s).

Usage: python scripts/demo_v2.py --tag <synthetic output tag, e.g. Ours_s0> --culane_tag <tag in runs/culane_out>
       [--mask_kind est] [--label "Ours"]
Needs runs/outputs/<tag>/test/*.png, runs/yolop_pred/<tag>/synth_test/*.npz, results/per_image/<tag>_test.csv,
runs/culane_out/<culane_tag>/<seq>/*.png and runs/culane_pred/{raw,<culane_tag>}/... for the sequence.
"""
import argparse
import csv
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_dilation

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from eval import det_metrics as D  # noqa: E402
from eval import lane_metrics as L  # noqa: E402
from eval.run_yolop import gt_vehicles, stem_map  # noqa: E402

FF = os.environ.get("FFMPEG", "/data/aarora24/miniconda3/envs/t2v/bin/ffmpeg")
CUL = os.path.join(ROOT, "data", "raw", "culane")
SYN_ROOT = os.path.join(ROOT, "data", "raw", "osr_synth")
SEQ = "driver_100_30frame/05251520_0434.MP4"
W, H, FPS = 1920, 1080, 24
BG = (16, 18, 22)
YEL, GRN, RED, WHT = (255, 205, 0), (60, 220, 100), (240, 60, 60), (255, 255, 255)
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def font(size, bold=True):
    return ImageFont.truetype(BOLD if bold else REG, size)


def canvas():
    return Image.new("RGB", (W, H), BG)


def text(d, xy, s, size, fill=WHT, bold=True, anchor="la"):
    d.text(xy, s, fill=fill, font=font(size, bold), anchor=anchor)


def load(p, size=None):
    im = Image.open(p).convert("RGB")
    return im.resize(size, Image.LANCZOS) if size else im


def outline(im, mask, color=YEL, width=3):
    a = np.asarray(im).copy()
    m = np.asarray(Image.fromarray((mask >= 0.5).astype(np.uint8) * 255).resize(im.size, Image.NEAREST)) > 0
    edge = binary_dilation(m, iterations=width) & ~m
    a[edge] = color
    return Image.fromarray(a)


def bbox(mask, pad=20, aspect=16 / 9, max_frac=0.4):
    """Zoom window (16:9) around the shadow, at most max_frac of the frame width (centred on the shadow's
    densest part when the shadow is larger than that)."""
    ys, xs = np.nonzero(mask >= 0.5)
    y0, y1, x0, x1 = ys.min() - pad, ys.max() + pad, xs.min() - pad, xs.max() + pad
    if x1 - x0 > max_frac * mask.shape[1] or y1 - y0 > max_frac * mask.shape[1] / aspect:
        from scipy.ndimage import uniform_filter
        ww = int(max_frac * mask.shape[1])
        hh = int(ww / aspect)
        dens = uniform_filter((mask >= 0.5).astype(np.float64), (hh, ww))
        cy, cx = np.unravel_index(np.argmax(dens), dens.shape)
        y0, y1, x0, x1 = cy - hh / 2, cy + hh / 2, cx - ww / 2, cx + ww / 2
    h, w = y1 - y0, x1 - x0
    if w / max(h, 1) < aspect:
        c, w = (x0 + x1) / 2, h * aspect
        x0, x1 = c - w / 2, c + w / 2
    else:
        c, h = (y0 + y1) / 2, w / aspect
        y0, y1 = c - h / 2, c + h / 2
    Hm, Wm = mask.shape
    w, h = min(x1 - x0, Wm), min(y1 - y0, Hm)
    x0, y0 = min(max(x0, 0), Wm - w), min(max(y0, 0), Hm - h)
    return int(x0), int(y0), int(x0 + w), int(y0 + h)


def boxes(im, dets, gt, scale):
    d = ImageDraw.Draw(im)
    for b in gt:
        d.rectangle([v * scale for v in b], outline=WHT, width=2)
    for b in dets:
        d.rectangle([v * scale for v in b[:4]], outline=RED, width=4)
    return im


def title_card(frames, label, clabel):
    c = canvas()
    d = ImageDraw.Draw(c)
    text(d, (W // 2, 300), "Fourier-domain shadow removal for driving scenes", 64, anchor="mm")
    text(d, (W // 2, 390), "Team OSR · EN.520.612 Machine Learning for Signal Processing · JHU", 34, (190, 190, 190), False, "mm")
    lines = [("What you will see", 40, YEL),
             (f"1. Synthetic shadows on BDD100K road images: input, {label} output, ground truth", 34, WHT),
             ("   Watch the shadow (yellow outline) disappear, and YOLOP's car boxes (red) change", 34, (200, 200, 200)),
             ("2. Real shadows on CULane: lane detection (UFLDv2) before and after removal", 34, WHT),
             (f"   model: {clabel}; heatmap = which pixels it changed", 34, (200, 200, 200))]
    y = 520
    for s, sz, col in lines:
        text(d, (360, y), s, sz, col, bold=(col == YEL))
        y += sz + 26
    frames += [c] * (4 * FPS)


def per_image(tag, split="test"):
    p = os.path.join(ROOT, "results", "per_image", f"{tag}_{split}.csv")
    return {r["stem"]: float(r["psnr_in"]) for r in csv.DictReader(open(p))}


def yolop(method, stem, gt, mask, split="test"):
    o = np.load(os.path.join(ROOT, "runs", "yolop_pred", method, "synth_" + split, stem + ".npz"))
    det = o["det_op"]
    det = det[det[:, 4] >= 0.25] if len(det) else det
    r = D.per_image_shadow_errors(det[:, :4], det[:, 4], gt, mask)
    return r, det


def pick_examples(tag, n_yolop=3, n_psnr=2):
    """YOLOP-fix examples come from the original and the hard test set (the hard ones are labelled as the extra
    setting); PSNR-gain examples from the original test set only. One example per image."""
    labs = stem_map(os.path.join(ROOT, "data", "raw", "bdd100k", "dronefreak_BDD100K", "data", "labels", "100k", "val"), [".json"])
    rows = []
    for split in ("test", "test_hard"):
        if not os.path.exists(os.path.join(ROOT, "results", "per_image", f"{tag}_{split}.csv")):
            continue
        ours, base = per_image(tag, split), per_image("B0_s0", split)
        for s in ours:
            mask = np.asarray(Image.open(os.path.join(SYN_ROOT, split, "mask", s + ".png"))) / 255.0
            gt = gt_vehicles(labs[s], 0.5, 0.5)
            r_in, d_in = yolop("shadowed", s, gt, mask, split)
            r_out, d_out = yolop(tag, s, gt, mask, split)
            e_in = r_in["missed_in_shadow"] + r_in["phantoms"]
            e_out = r_out["missed_in_shadow"] + r_out["phantoms"]
            rows.append(dict(stem=s, split=split, mask=mask, gt=gt, d_in=d_in, d_out=d_out, r_in=r_in, r_out=r_out,
                             fix=e_in - e_out, gain=ours[s] - base[s], area=float((mask >= 0.5).mean())))
    by_fix, used = [], set()
    for r in sorted([r for r in rows if r["fix"] > 0], key=lambda r: (-r["fix"], -r["gain"])):
        if r["stem"] not in used and len(by_fix) < n_yolop:
            by_fix.append(r)
            used.add(r["stem"])
    rows = [r for r in rows if r["split"] == "test"]
    by_gain = sorted([r for r in rows if r["area"] >= 0.05 and r["stem"] not in used], key=lambda r: -r["gain"])[:n_psnr]
    return by_fix + by_gain


def err_text(r):
    parts = []
    if r["phantoms"]:
        parts.append(f"{r['phantoms']} phantom box" + ("es" if r["phantoms"] > 1 else ""))
    if r["missed_in_shadow"]:
        parts.append(f"{r['missed_in_shadow']} missed car" + ("s" if r["missed_in_shadow"] > 1 else ""))
    return ", ".join(parts) if parts else "no shadow errors"


def synthetic_segment(frames, ex, tag, label, idx, n):
    s, mask, sp = ex["stem"], ex["mask"], ex["split"]
    SYN = os.path.join(SYN_ROOT, sp)
    hard = " · hard-shadow test (extra setting)" if sp == "test_hard" else ""
    srcs = [os.path.join(SYN, "shadow", s + ".png"), os.path.join(ROOT, "runs", "outputs", tag, sp, s + ".png"),
            os.path.join(SYN, "clean", s + ".png")]
    full = [load(p) for p in srcs]
    caps = ["Input with shadow", "After our removal", "Ground truth"]
    # (a) three panels + zoomed insets: 2.5 s
    pw, ph = 608, 342
    c = canvas()
    d = ImageDraw.Draw(c)
    text(d, (40, 28), f"Synthetic shadows on BDD100K · Selected example {idx}/{n}{hard}", 40 if not hard else 34)
    text(d, (40, 82), f"model: {label} · yellow = shadow outline (the mask our model is given) · bottom row = zoom on the shadow",
         28, (190, 190, 190), False)
    x0, y0, x1, y1 = bbox(mask)
    for i, (im, cap) in enumerate(zip(full, caps)):
        x = 24 + i * (pw + 20)
        text(d, (x + pw // 2, 150), cap, 36, YEL if i == 1 else WHT, anchor="mm")
        c.paste(outline(im.resize((pw, ph), Image.LANCZOS), mask), (x, 185))
        z = im.crop((x0, y0, x1, y1)).resize((pw, ph), Image.LANCZOS)
        c.paste(outline(z, np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).crop((x0, y0, x1, y1)).resize((pw, ph))) / 255.0), (x, 560))
        d.rectangle([x, 560, x + pw - 1, 560 + ph - 1], outline=(120, 120, 120), width=2)
    psnr_line = f"PSNR inside the shadow: +{ex['gain']:.1f} dB vs the input" if ex["gain"] > 0 else ""
    text(d, (W // 2, 975), psnr_line, 40, GRN, anchor="mm")
    frames += [c] * int(2.5 * FPS)
    # (b) before/after wipe with YOLOP boxes: 3 s
    bw, bh = 1280, 720
    sc = bw / 640
    a = boxes(outline(full[0].resize((bw, bh), Image.LANCZOS), mask), ex["d_in"], ex["gt"], sc)
    b = boxes(outline(full[1].resize((bw, bh), Image.LANCZOS), mask), ex["d_out"], ex["gt"], sc)
    nf = 3 * FPS
    for k in range(nf):
        t = k / (nf - 1)
        pos = 0.5 - 0.5 * np.cos(2 * np.pi * min(1.0, t * 1.25))  # 0 -> 1 -> 0, then hold on the input/output split
        xs = int(bw * (0.08 + 0.84 * pos)) if t < 0.8 else bw // 2
        c = canvas()
        d = ImageDraw.Draw(c)
        text(d, (40, 28), f"Before / after wipe, YOLOP vehicles · Selected example {idx}/{n}{hard}", 40 if not hard else 34)
        frame = Image.new("RGB", (bw, bh))
        frame.paste(b.crop((0, 0, xs, bh)), (0, 0))
        frame.paste(a.crop((xs, 0, bw, bh)), (xs, 0))
        ImageDraw.Draw(frame).line([(xs, 0), (xs, bh)], fill=WHT, width=5)
        c.paste(frame, (40, 110))
        text(d, (40 + xs - 16, 130), f"◀ {label}", 34, YEL, anchor="ra") if xs > 260 else None
        text(d, (40 + xs + 16, 130), "Input ▶", 34, WHT) if xs < bw - 200 else None
        X = 1360
        text(d, (X, 160), "YOLOP on the input", 32)
        text(d, (X, 205), err_text(ex["r_in"]), 32, RED if ex["fix"] > 0 else (200, 200, 200), False)
        text(d, (X, 290), f"YOLOP on {label}", 32, YEL)
        text(d, (X, 335), err_text(ex["r_out"]), 32, GRN if ex["fix"] > 0 else (200, 200, 200), False)
        text(d, (X, 470), "red box = YOLOP vehicle", 26, RED, False)
        text(d, (X, 510), "white box = ground-truth vehicle", 26, WHT, False)
        text(d, (X, 550), "yellow = shadow outline", 26, YEL, False)
        frames.append(c)


def heat(before, after):
    diff = np.abs(after.astype(np.float64) - before.astype(np.float64)).mean(-1) / 255.0
    v = np.clip(diff / 0.15, 0, 1)
    import matplotlib
    rgb = (matplotlib.colormaps["inferno"](v)[..., :3] * 255).astype(np.uint8)
    base = (before.astype(np.float64) * 0.35).astype(np.uint8)
    a = (v[..., None] > 0.02)
    return np.where(a, (0.25 * base + 0.75 * rgb).astype(np.uint8), base)


def draw_lanes(im, pred, gt, scale):
    d = ImageDraw.Draw(im)
    iou = L.iou_matrix(pred, gt) if pred and gt else np.zeros((len(pred), len(gt)))
    for i, lane in enumerate(pred):
        ok = len(gt) and iou[i].max() >= 0.5
        pts = [(float(x) * scale, float(y) * scale) for x, y in lane]
        if len(pts) > 1:
            d.line(pts, fill=GRN if ok else RED, width=7)
    return im


def culane_segment(frames, ctag, label, mask_kind, step=4, hold=8):
    names = [l.strip() for l in open(os.path.join(ROOT, "data", "lists", "demo_seq.txt")) if l.strip()][::step]
    tot = {"raw": np.zeros(3, int), ctag: np.zeros(3, int)}
    pw = 930
    sc = pw / 1640
    ph = int(590 * sc)
    for n in names:
        rel = n.lstrip("/")
        gt = L.read_culane_lines(os.path.join(CUL, rel[:-3] + "lines.txt"))
        raw = np.asarray(Image.open(os.path.join(CUL, rel)).convert("RGB"))
        out = np.asarray(Image.open(os.path.join(ROOT, "runs", "culane_out", ctag, rel[:-3] + "png")).convert("RGB"))
        c = canvas()
        d = ImageDraw.Draw(c)
        text(d, (40, 24), "Real shadows (CULane test video), lane detection with UFLDv2", 40)
        text(d, (40, 78), f"model: {label} · green = lane that matches the ground truth · red = false lane · frames 1 s apart",
             28, (190, 190, 190), False)
        for i, (meth, img, cap) in enumerate((("raw", raw, "Input with real shadows"), (ctag, out, "After our removal"))):
            pred = L.read_culane_lines(os.path.join(ROOT, "runs", "culane_pred", meth, rel[:-3] + "lines.txt"))
            tot[meth] += L.image_counts(pred, gt)
            im = draw_lanes(Image.fromarray(img).resize((pw, ph), Image.LANCZOS), pred, gt, sc)
            x = 20 + i * (pw + 20)
            text(d, (x + pw // 2, 150), cap, 36, YEL if i else WHT, anchor="mm")
            c.paste(im, (x, 180))
        hm = Image.fromarray(heat(raw, out)).resize((pw, ph), Image.LANCZOS)
        c.paste(hm, (20, 560))
        text(d, (980, 590), "What the model changed", 36, YEL)
        text(d, (980, 640), "bright = pixels our model edited", 28, WHT, False)
        text(d, (980, 680), "(mean |output − input|, dark = untouched)", 28, (190, 190, 190), False)
        f_raw = L.f1_from_counts(*tot["raw"])["f1"] * 100
        f_us = L.f1_from_counts(*tot[ctag])["f1"] * 100
        text(d, (980, 790), "Lane F1 on this video so far", 32)
        col = GRN if f_us > f_raw + 0.05 else (WHT if abs(f_us - f_raw) <= 0.05 else RED)
        text(d, (980, 845), f"input {f_raw:.1f}", 40)
        text(d, (980, 900), f"after removal {f_us:.1f}", 40, col)
        text(d, (980, 960), label, 28, (190, 190, 190), False)
        frames += [c] * hold
    return {k: L.f1_from_counts(*v) for k, v in tot.items()}


def end_card(frames, label, cul):
    c = canvas()
    d = ImageDraw.Draw(c)
    text(d, (W // 2, 420), "Thank you", 72, anchor="mm")
    text(d, (W // 2, 520), "Code, tables and this video: github.com/AADYA-ARORA/mlsp_project", 34, (190, 190, 190), False, "mm")
    frames += [c] * (2 * FPS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--culane_tag", required=True)
    ap.add_argument("--mask_kind", default="est")
    ap.add_argument("--label", default="Ours")
    ap.add_argument("--culane_label", default=None, help="label of the real-image setting (default: --label)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "demo", "osr_demo.mp4"))
    ap.add_argument("--preview", action="store_true", help="write sampled frames only")
    a = ap.parse_args()
    frames = []
    title_card(frames, a.label, a.culane_label or a.label)
    exs = pick_examples(a.tag)
    marks = {"title": 0}
    for i, ex in enumerate(exs):
        marks[f"ex{i + 1}"] = len(frames)
        synthetic_segment(frames, ex, a.tag, a.label, i + 1, len(exs))
    marks["culane"] = len(frames)
    cul = culane_segment(frames, a.culane_tag, a.culane_label or a.label, a.mask_kind)
    marks["end"] = len(frames)
    end_card(frames, a.label, cul)
    print("examples:", [(e["stem"], e["split"], e["fix"], round(e["gain"], 2)) for e in exs])
    print("culane sequence F1:", cul, "frames", len(frames), "seconds", len(frames) / FPS)
    tmp = os.path.join(ROOT, "runs", "demo_frames_v2")
    os.makedirs(tmp, exist_ok=True)
    prev = os.path.join(ROOT, "runs", "demo_preview")
    os.makedirs(prev, exist_ok=True)
    for k, v in marks.items():
        for off in (0, FPS * 2):
            if v + off < len(frames):
                frames[v + off].save(os.path.join(prev, f"{k}_{off}.png"))
    frames[marks["ex1"] + int(3.5 * FPS)].save(os.path.join(prev, "wipe_mid.png"))
    frames[marks["culane"] + 10 * 8].save(os.path.join(ROOT, "results", "demo", "poster.png"))
    if a.preview:
        return
    for f in os.listdir(tmp):
        os.remove(os.path.join(tmp, f))
    last = None
    for i, f in enumerate(frames):
        p = os.path.join(tmp, f"{i:05d}.png")
        if f is last:
            os.link(os.path.join(tmp, f"{i - 1:05d}.png"), p)
        else:
            f.save(p, compress_level=1)
        last = f
    subprocess.run([FF, "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", os.path.join(tmp, "%05d.png"),
                    "-c:v", "libopenh264", "-b:v", "6M", "-pix_fmt", "yuv420p", a.out], check=True)
    print("wrote", a.out, round(os.path.getsize(a.out) / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
