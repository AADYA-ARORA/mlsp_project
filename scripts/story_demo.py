"""Story demo video: results/demo/osr_demo_final.mp4 (1920x1080, 30 fps, H.264, about 40 s).

Opening card -> 3 synthetic examples (input, shadow map overlay, wipe to Ours, Ours | ground truth)
-> phantom example (YOLOP boxes, wipe to Ours) -> one real CULane frame (SILT map, wipe, UFLDv2 lanes) -> closing card.
Examples are the ones in results/figures/final/selection.md (Ours = A2 50k seed 0; real frame: mask-robust Ours + SILT).

Usage: python scripts/story_demo.py [--preview]  (--preview writes sampled frames to runs/story_preview/demo/ only)
"""
import argparse
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from story_figures import BOLD, CUL, GRID_REAL, GRID_SYN, OURS, PHANTOM, SYN  # noqa: E402

FF = "/mnt/store/aarora24/mlsp_shadow/venv/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2"
W, H, FPS = 1920, 1080, 30
BG = np.array([23, 26, 30], np.float32)            # #171A1E
BLUE = np.array([43, 123, 214], np.float32)        # #2B7BD6
WHITE = (255, 255, 255)
GREEN, RED = (46, 204, 113), (226, 54, 54)
M = 96                                             # margin


def F(size):
    return ImageFont.truetype(BOLD, size)


def ease(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def arr(im):
    return np.asarray(im.convert("RGB"), np.float32)


def load(p, size=(W, H)):
    return arr(Image.open(p).convert("RGB").resize(size, Image.LANCZOS))


def mask_arr(p, size=(W, H)):
    return np.asarray(Image.open(p).convert("L").resize(size, Image.LANCZOS), np.float32)[..., None] / 255.0


def canvas():
    return np.broadcast_to(BG, (H, W, 3)).copy()


def caption(frame, text, alpha=1.0, y=None, size=64, where="bottom"):
    """Caption on a dark rounded pill, bottom-left, fading with alpha."""
    if alpha <= 0 or not text:
        return frame
    im = Image.fromarray(np.clip(frame, 0, 255).astype(np.uint8))
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    f = F(size)
    x0, y0, x1, y1 = d.textbbox((0, 0), text, font=f, anchor="ls")
    tw = x1 - x0
    px, py = 34, 22
    by = (H - M if y is None else y)
    d.rounded_rectangle([M, by - size - py, M + tw + 2 * px, by + py * 0.6], radius=18, fill=(23, 26, 30, int(215 * alpha)))
    d.text((M + px, by - 6), text, font=f, fill=(255, 255, 255, int(255 * alpha)), anchor="ls")
    im = Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB")
    return arr(im)


def title_card(text, sub=None):
    im = Image.new("RGB", (W, H), tuple(BG.astype(int)))
    d = ImageDraw.Draw(im)
    d.text((2 * M, H // 2 + 30), text, font=F(84), fill=WHITE, anchor="ls")
    if sub:
        d.text((2 * M, H // 2 + 120), sub, font=F(44), fill=(138, 144, 153), anchor="ls")
    return arr(im)


class Video:
    """Streams frames to ffmpeg (or nowhere, in preview mode); keeps only counters and preview stills."""

    def __init__(self, sink=None, pdir=None):
        self.sink, self.pdir, self.n, self.marks, self.pending = sink, pdir, 0, {}, []

    def mark(self, k):
        self.marks[k] = self.n
        self.pending += [(self.n, f"{k}_0"), (self.n + FPS // 2, f"{k}_h"), (self.n + FPS, f"{k}_1")]

    def _emit(self, f, count=1):
        b = np.clip(f, 0, 255).astype(np.uint8)
        for i in range(count):
            for (fi, name) in self.pending:
                if fi == self.n and self.pdir:
                    Image.fromarray(b).save(os.path.join(self.pdir, name + ".jpg"), quality=90)
            if self.sink:
                self.sink.write(b.tobytes())
            self.n += 1

    def hold(self, f, sec):
        self._emit(f, int(round(sec * FPS)))

    def anim(self, fn, sec):
        n = int(round(sec * FPS))
        for k in range(n):
            self._emit(fn(k / max(n - 1, 1)))

    def fade(self, a, b, sec=0.5):
        self.anim(lambda t: a + (b - a) * ease(t), sec)


def wipe(a, b, t, line=True):
    """Left-to-right wipe from a to b; t in [0, 1]."""
    x = int(round(ease(t) * W))
    out = a.copy()
    out[:, :x] = b[:, :x]
    if line and 0 < x < W:
        out[:, max(x - 3, 0):x + 3] = 255
    return out


def side_by_side(left, right, l_lab, r_lab):
    pw = (W - 2 * M - 64) // 2
    ph = pw * 9 // 16
    c = Image.new("RGB", (W, H), tuple(BG.astype(int)))
    y = (H - ph) // 2 + 30
    xs = (M, W - M - pw)
    for x, img, lab, col in ((xs[0], left, l_lab, (43, 123, 214)), (xs[1], right, r_lab, WHITE)):
        c.paste(Image.fromarray(img.astype(np.uint8)).resize((pw, ph), Image.LANCZOS), (x, y))
        ImageDraw.Draw(c).text((x, y - 30), lab, font=F(60), fill=col, anchor="ls")
    return arr(c)


def synthetic(v, stem, k):
    sh = load(os.path.join(SYN, "test", "shadow", stem + ".png"))
    ou = load(os.path.join(ROOT, "runs", "outputs", f"{OURS}_s0", "test", stem + ".png"))
    cl = load(os.path.join(SYN, "test", "clean", stem + ".png"))
    m = mask_arr(os.path.join(SYN, "test", "mask", stem + ".png"))
    over = sh * (1 - 0.7 * m) + BLUE * 0.7 * m
    v.mark(f"syn{k}")
    v.hold(caption(sh, "A road with a shadow"), 0.6)
    v.anim(lambda t: caption(sh + (over - sh) * ease(t), "Shadow map in"), 1.0)
    v.hold(caption(over, "Shadow map in"), 0.6)
    v.anim(lambda t: caption(over + (sh - over) * ease(t), "Shadow map in", 1 - ease(t)), 0.4)
    v.mark(f"syn{k}_wipe")
    v.anim(lambda t: caption(wipe(sh, ou, t), "Shadow removed", ease(t * 3)), 2.4)
    v.hold(caption(ou, "Shadow removed"), 0.5)
    sbs = side_by_side(ou, cl, "Ours", "Ground truth")
    v.fade(ou, sbs, 0.5)
    v.mark(f"syn{k}_sbs")
    v.hold(sbs, 1.3)
    return sbs


def draw_boxes(img, boxes, colors, widths):
    im = Image.fromarray(img.astype(np.uint8))
    d = ImageDraw.Draw(im)
    for b, c, w in zip(boxes, colors, widths):
        d.rectangle(b, outline=c, width=w)
    return arr(im)


def phantom_seg(v, prev):
    from eval import det_metrics as D
    from eval.run_yolop import gt_vehicles, stem_map
    s, sp = PHANTOM
    labs = stem_map(os.path.join(ROOT, "data/raw/bdd100k/dronefreak_BDD100K/data/labels/100k/val"), [".json"])
    mask = np.asarray(Image.open(os.path.join(SYN, sp, "mask", s + ".png"))) / 255.0
    gt = gt_vehicles(labs[s], 0.5, 0.5)
    sc = W / 640
    imgs = []
    for meth, src in (("shadowed", os.path.join(SYN, sp, "shadow", s + ".png")),
                      (f"{OURS}_s0", os.path.join(ROOT, "runs", "outputs", f"{OURS}_s0", sp, s + ".png"))):
        img = load(src)
        o = np.load(os.path.join(ROOT, "runs", "yolop_pred", meth, "synth_" + sp, s + ".npz"))["det_op"]
        o = o[o[:, 4] >= 0.25]
        bx, cols, ws = [], [], []
        for b in o:
            ph = D.per_image_shadow_errors(b[None, :4], b[None, 4], gt, mask)["phantoms"]
            r = [b[0] * sc, b[1] * sc, b[2] * sc, b[3] * sc]
            if ph:
                p = 14
                bx.append([r[0] - p, r[1] - p, r[2] + p, r[3] + p]); cols.append(RED); ws.append(10)
            else:
                bx.append(r); cols.append(WHITE if meth == "shadowed" else GREEN); ws.append(4 if meth == "shadowed" else 5)
        imgs.append(draw_boxes(img, bx, cols, ws))
    a, b = imgs
    v.fade(prev, caption(a, "The car sees a phantom"), 0.6)
    v.mark("phantom")
    v.hold(caption(a, "The car sees a phantom"), 1.5)
    v.mark("phantom_wipe")
    v.anim(lambda t: caption(wipe(a, b, t), "Phantom gone", ease(t * 3)), 1.8)
    v.hold(caption(b, "Phantom gone"), 1.2)
    return b


def lanes(img, pred_file, scale, color):
    from eval import lane_metrics as L
    im = Image.fromarray(img.astype(np.uint8))
    d = ImageDraw.Draw(im)
    for lane in L.read_culane_lines(pred_file):
        pts = [(float(x) * scale[0], float(y) * scale[1]) for x, y in lane]
        if len(pts) > 1:
            d.line(pts, fill=color, width=9, joint="curve")
    return arr(im)


def real_seg(v, prev):
    n = GRID_REAL[0][:-4]
    rw, rh = W, int(W * 590 / 1640)
    y0 = (H - rh) // 2 - 40
    raw = load(os.path.join(CUL, n + ".jpg"), (rw, rh))
    out = load(os.path.join(ROOT, "runs", "culane_out", "robust_silt_s0", n + ".png"), (rw, rh))
    m = mask_arr(os.path.join(ROOT, "runs", "culane_out", "_masks", "silt", n + ".png"), (rw, rh))
    sc = (rw / 1640, rh / 590)
    raw_l = lanes(raw, os.path.join(ROOT, "runs", "culane_pred", "raw", n + ".lines.txt"), sc, GREEN)
    out_l = lanes(out, os.path.join(ROOT, "runs", "culane_pred", "robust_silt_s0", n + ".lines.txt"), sc, GREEN)
    over = raw * (1 - 0.7 * m) + BLUE * 0.7 * m

    def put(img):
        c = canvas()
        c[y0:y0 + rh] = img
        return c

    def cap(f, text, a=1.0):
        return caption(f, text, a, y=y0 + rh + 150)

    v.fade(prev, cap(put(raw), "A real road"), 0.6)
    v.mark("real")
    v.hold(cap(put(raw), "A real road"), 0.9)
    v.anim(lambda t: cap(put(raw + (over - raw) * ease(t)), "Shadow map from a detector"), 1.0)
    v.hold(cap(put(over), "Shadow map from a detector"), 0.8)
    v.anim(lambda t: cap(put(over + (raw_l - over) * ease(t)), "Lanes found", ease(t)), 0.6)
    v.hold(cap(put(raw_l), "Lanes found"), 0.8)
    v.mark("real_wipe")
    v.anim(lambda t: cap(put(wipe(raw_l, out_l, t)), "After removal: lanes kept", ease(t * 3)), 2.2)
    v.hold(cap(put(out_l), "After removal: lanes kept"), 1.2)
    return put(out_l)


def build(v):
    v.mark("open")
    t1 = title_card("Shadow map in → shadow-free road out")
    v.fade(canvas(), t1, 0.5)
    v.hold(t1, 2.0)
    prev = t1
    first = load(os.path.join(SYN, "test", "shadow", GRID_SYN[0][0] + ".png"))
    for k, (stem, _) in enumerate([GRID_SYN[0], GRID_SYN[1], GRID_SYN[2]]):
        sh = load(os.path.join(SYN, "test", "shadow", stem + ".png"))
        v.fade(prev, caption(sh, "A road with a shadow"), 0.5)
        prev = synthetic(v, stem, k + 1)
    prev = phantom_seg(v, prev)
    prev = real_seg(v, prev)
    end = title_card("Same road. No shadow.")
    v.fade(prev, end, 0.6)
    v.mark("end")
    v.hold(end, 2.4)
    v.fade(end, canvas(), 0.5)
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "demo", "osr_demo_final.mp4"))
    a = ap.parse_args()
    pdir = os.path.join(ROOT, "runs", "story_preview", "demo")
    os.makedirs(pdir, exist_ok=True)
    p = None
    if not a.preview:
        p = subprocess.Popen([FF, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                              "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "16",
                              "-pix_fmt", "yuv420p", "-profile:v", "high", "-movflags", "+faststart", a.out],
                             stdin=subprocess.PIPE)
    v = Video(p.stdin if p else None, pdir)
    build(v)
    print("frames", v.n, "seconds", round(v.n / FPS, 1), v.marks)
    if p:
        p.stdin.close()
        p.wait()
        print("wrote", a.out, round(os.path.getsize(a.out) / 1e6, 1), "MB")
        # poster: the frame in the middle of the first wipe
        t = (v.marks["syn1_wipe"] + int(1.4 * FPS)) / FPS
        subprocess.run([FF, "-y", "-loglevel", "error", "-ss", f"{t:.3f}", "-i", a.out, "-frames:v", "1",
                        os.path.join(ROOT, "results", "demo", "poster_final.png")], check=True)


if __name__ == "__main__":
    main()
