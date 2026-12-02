"""S17 demo video: raw vs de-shadowed driving frames with UFLDv2 lanes, then YOLOP on synthetic shadows.

Clip 1: CULane sequence driver_100_30frame/05251520_0434.MP4 (the test video with the most frames in the
official shadow split; frames are 1 s apart). Left: raw + UFLDv2 lanes. Right: A3 (seed 0) output with the
estimated mask outline + UFLDv2 lanes. Green = lane matched to ground truth (IoU >= 0.5), red = false lane.
Clip 2: synthetic BDD test images, YOLOP vehicle boxes on shadowed input vs A3 output. Images picked by a
fixed rule: the 6 test images with the largest drop in (missed-in-shadow + phantoms) from shadowed to A3,
then the 2 with the largest increase (shown as failures).

Run after: eval.culane_apply + eval.run_culane on data/lists/demo_seq.txt for raw and A3_s0.
Usage: python scripts/demo.py   -> results/demo/osr_demo.mp4
"""
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from eval import det_metrics as D  # noqa: E402
from eval import lane_metrics as L  # noqa: E402
from eval.run_yolop import gt_vehicles, stem_map  # noqa: E402

FF = os.environ.get("FFMPEG", "/data/aarora24/miniconda3/envs/t2v/bin/ffmpeg")
CUL = os.path.join(ROOT, "data", "raw", "culane")
PRED = os.path.join(ROOT, "runs", "culane_pred")
SYN = os.path.join(ROOT, "data", "raw", "osr_synth", "test")
TAG = "A3_s0"
W = 1640
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def font(size):
    try:
        return ImageFont.truetype(FONT, size)
    except OSError:
        return ImageFont.load_default()


def header(text, w, h=60, size=30, sub=None):
    im = Image.new("RGB", (w, h), (20, 20, 20))
    d = ImageDraw.Draw(im)
    d.text((16, 10 if sub else 14), text, fill=(255, 255, 255), font=font(size))
    if sub:
        d.text((16, 10 + size + 4), sub, fill=(200, 200, 200), font=font(size // 2 + 2))
    return np.asarray(im)


def draw_lanes(img, pred, gt):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    iou = L.iou_matrix(pred, gt) if pred and gt else np.zeros((len(pred), len(gt)))
    for i, lane in enumerate(pred):
        ok = len(gt) and iou[i].max() >= 0.5
        pts = [tuple(map(float, p)) for p in lane]
        if len(pts) > 1:
            d.line(pts, fill=(40, 220, 90) if ok else (235, 60, 60), width=9)
    return np.asarray(im)


def contour_overlay(img, mask, color=(255, 212, 0)):
    from scipy.ndimage import binary_dilation
    m = mask >= 0.5
    edge = binary_dilation(m, iterations=2) & ~m
    out = img.copy()
    out[edge] = color
    return out


def clip_culane(frames_out):
    seq = "driver_100_30frame/05251520_0434.MP4"
    names = sorted(f"{seq}/{f}" for f in os.listdir(os.path.join(CUL, seq)) if f.endswith(".jpg"))
    tot = {"raw": np.zeros(3, int), TAG: np.zeros(3, int)}
    for n in names:
        gt = L.read_culane_lines(os.path.join(CUL, n[:-3] + "lines.txt"))
        panels = []
        for meth, path, title in (("raw", os.path.join(CUL, n), "raw camera frame"),
                                  (TAG, os.path.join(ROOT, "runs", "culane_out", TAG, n[:-3] + "png"), "after OSR A3 shadow removal")):
            img = np.asarray(Image.open(path).convert("RGB"))
            pred = L.read_culane_lines(os.path.join(PRED, meth, n[:-3] + "lines.txt"))
            tot[meth] += L.image_counts(pred, gt)
            if meth == TAG:
                mp = os.path.join(ROOT, "runs", "culane_out", "_masks", "est", n[:-3] + "png")
                if os.path.exists(mp):
                    img = contour_overlay(img, np.asarray(Image.open(mp).resize((img.shape[1], img.shape[0]))) / 255.0)
            img = draw_lanes(img, pred, gt)
            f1 = L.f1_from_counts(*tot[meth])["f1"]
            panels.append(np.vstack([header(f"{title}   |   lane F1 so far: {100 * f1:.1f}", img.shape[1], 50, 26), img]))
        frame = np.vstack(panels)  # stacked vertically: 1640 wide
        frame = np.vstack([header("Real shadows (CULane, UFLDv2 lanes)", W, 70, 30,
                                  "green = correct lane, red = false lane, yellow = estimated shadow mask; frames 1 s apart"), frame])
        frames_out.append(frame)
    return tot


def yolop_errors(method, stem, gt, mask):
    o = np.load(os.path.join(ROOT, "runs", "yolop_pred", method, "synth_test", stem + ".npz"))
    r = D.per_image_shadow_errors(o["det_op"][:, :4], o["det_op"][:, 4], gt, mask)
    return r["missed_in_shadow"] + r["phantoms"], o["det_op"]


def clip_yolop(frames_out, hold=12):
    labs = stem_map(os.path.join(ROOT, "data", "raw", "bdd100k", "dronefreak_BDD100K", "data", "labels", "100k", "val"), [".json"])
    stems = [s.strip() for s in open(os.path.join(ROOT, "data", "splits", "test.txt")) if s.strip()]
    rows = []
    for s in stems:
        mask = np.asarray(Image.open(os.path.join(SYN, "mask", s + ".png"))) / 255.0
        gt = gt_vehicles(labs[s], 0.5, 0.5)
        e_sh, d_sh = yolop_errors("shadowed", s, gt, mask)
        e_a3, d_a3 = yolop_errors(TAG, s, gt, mask)
        rows.append((e_sh - e_a3, s, mask, gt, d_sh, d_a3, e_sh, e_a3))
    rows.sort(key=lambda r: -r[0])
    picks = [r for r in rows if r[0] > 0][:6] + [r for r in rows[::-1] if r[0] < 0][:2]
    for gain, s, mask, gt, d_sh, d_a3, e_sh, e_a3 in picks:
        panels = []
        for title, path, det, e in (("shadowed input", os.path.join(SYN, "shadow", s + ".png"), d_sh, e_sh),
                                    ("A3 output", os.path.join(ROOT, "runs", "outputs", TAG, "test", s + ".png"), d_a3, e_a3)):
            im = Image.fromarray(contour_overlay(np.asarray(Image.open(path).convert("RGB")), mask))
            d = ImageDraw.Draw(im)
            for b in gt:
                d.rectangle(list(map(float, b)), outline=(255, 255, 255), width=1)
            for b in det[:, :4]:
                d.rectangle(list(map(float, b)), outline=(235, 60, 60), width=3)
            im = im.resize((820, 461))
            panels.append(np.vstack([header(f"{title}: {e} shadow error(s)", 820, 50, 24), np.asarray(im)]))
        tag = "A3 helps" if gain > 0 else "failure case: A3 adds an error"
        frame = np.vstack([header(f"Synthetic shadows (BDD100K test), YOLOP vehicles: {tag}", W, 70, 30,
                                  "red = YOLOP detection, white = ground truth, yellow = shadow mask; "
                                  "shadow errors = missed vehicles in shadow + phantom boxes"),
                           np.hstack(panels)])
        frames_out += [frame] * hold
    return len(picks)


def main():
    out_dir = os.path.join(ROOT, "results", "demo")
    os.makedirs(out_dir, exist_ok=True)
    tmp = os.path.join(ROOT, "runs", "demo_frames")
    os.makedirs(tmp, exist_ok=True)
    frames = []
    tot = clip_culane(frames)
    n1 = len(frames)
    clip_yolop(frames)
    h = max(f.shape[0] for f in frames)
    for i, f in enumerate(frames):
        canvas = np.full((h + h % 2, W, 3), 20, np.uint8)
        y0 = (canvas.shape[0] - f.shape[0]) // 2
        canvas[y0: y0 + f.shape[0], : f.shape[1]] = f
        if i == n1 // 2:  # poster frame for the slide deck
            Image.fromarray(canvas).resize((1280, canvas.shape[0] * 1280 // W)).save(os.path.join(out_dir, "poster.png"))
        Image.fromarray(canvas).save(os.path.join(tmp, f"{i:05d}.png"))
    for f in os.listdir(tmp):
        if int(f[:5]) >= len(frames):
            os.remove(os.path.join(tmp, f))
    out = os.path.join(out_dir, "osr_demo.mp4")
    subprocess.run([FF, "-y", "-loglevel", "error", "-framerate", "6", "-i", os.path.join(tmp, "%05d.png"),
                    "-vf", "scale=1280:-2", "-c:v", "libopenh264", "-b:v", "3M", "-pix_fmt", "yuv420p", out], check=True)
    print("culane frames", n1, "total frames", len(frames), {k: L.f1_from_counts(*v) for k, v in tot.items()})
    print("wrote", out, os.path.getsize(out) / 1e6, "MB")


if __name__ == "__main__":
    main()
