"""Models and processing for the live demo (demo/app.py). No UI code here.

- Cast a shadow: synthetic shadows rendered with Eq. 1 (data/shadows.py) on our BDD test roads, so the map is
  known; the final Ours (A2, 50k iterations, seed 0) removes them. Phantom / missed definitions follow
  eval/det_metrics.py; the reference boxes are YOLOP's detections on the clean road.
- Real roads, Drive, Your photo: the shadow map is found automatically: SILT shadow detector x road-only map v2
  (scripts/road_masks.py: YOLOP drivable area grown 25 px, minus vehicle boxes and the car's hood, shadow components
  > 0.5% of the image). The mask-robust version of Ours removes them (chosen on CULane dev frames; see REAL_RUN).
- UFLDv2 finds lanes (CULane weights), YOLOP cars.
"""
import os
import sys
import time

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, map_coordinates

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from data.shadows import SHAPES, apply_shadow  # noqa: E402
from eval import det_metrics as D  # noqa: E402
from eval.image_metrics import psnr  # noqa: E402
from scripts.road_masks import road_keep, road_map_v2  # noqa: E402

OURS_RUN = "R2v12c_A2_50k_lr4e-4_s0"
ROBUST_RUN = "R2augv12c_A2_50k_lr4e-4_s0"
MIX_RUN = "Mix_A2_12k_lr1e-4_s0"
# Model for real frames (Real roads, Drive, Your photo). Ours-mix was not kept (BDD val -1.85 dB, rule: < 1 dB); between
# Ours and the mask-robust model, both with the road-only map v2, CULane shadow_dev lane F1 chose mask-robust (76.02 vs 75.76).
REAL_RUN = ROBUST_RUN
REAL_NAME = "Ours, mask-robust"
TEST = os.path.join(ROOT, "data", "raw", "osr_synth", "test", "clean")
ROADS = ["c62efadc-d5d01fc2", "b1f0efd9-e900c6e5", "bea4ac92-340863d9", "c6f14304-e9ad93b9",
         "c0f978fa-0651fdd0", "b85eb331-920d81fe", "c6d77a40-03423c96", "c90b5398-63556b1c"]
CUL = os.path.join(ROOT, "data", "raw", "culane")
SEQ = os.path.join(ROOT, "data", "lists", "demo_seq.txt")
STATS = os.path.join(ROOT, "runs", "culane_out", "_masks", "silt_road_stats.csv")  # road-only map area per test frame

BLUE = (43, 123, 214)
RED = (220, 50, 47)
AMBER = (245, 166, 35)
GREEN = (46, 204, 113)
WHITE = (255, 255, 255)


def font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def to_u8(x):
    return np.round(np.clip(x, 0, 1) * 255).astype(np.uint8)


def to_f(x):
    return np.asarray(x, dtype=np.float64) / 255.0


# Gallery frames for "Real roads": picked by a fixed rule (scripts/demo_pick_frames.py --tag robust_road25 ->
# runs/demo_pick/picked.txt, results/demo/real_frames.csv):
# the top 10 CULane shadow_300 frames by mean brightness gain inside the road shadow, among frames with a solid shadow
# (overpass, building, dense tree) and no drop in lane F1. Best cases by construction, not typical ones.
PICKED = os.path.join(ROOT, "runs", "demo_pick", "picked.txt")


def example_frames(n=10):
    if not os.path.exists(PICKED):
        return []
    return [l.split()[0] for l in open(PICKED) if l.strip()][:n]


def culane_half(rel):
    """A CULane frame at half resolution (820x295) and the row where the car's hood starts (None if no hood)."""
    from scripts.road_masks import hood_mask
    full = Image.open(os.path.join(CUL, rel)).convert("RGB")
    small = np.asarray(full.resize((full.width // 2, full.height // 2), Image.BOX))
    hm = hood_mask(rel, small.shape[:2])
    return small, (int(np.argmax(hm.any(1))) if hm.any() else None)


def road_image(i):
    return np.asarray(Image.open(os.path.join(TEST, ROADS[i] + ".png")).convert("RGB"))


def fit_640(img_u8):
    """Uploaded photos: resize to 640 px wide, height rounded to a multiple of 8."""
    im = Image.fromarray(img_u8).convert("RGB")
    w, h = im.size
    nh = max(64, int(round(h * 640 / w / 8)) * 8)
    return np.asarray(im.resize((640, nh), Image.BICUBIC))


# ------------------------------------------------------------------ shadows
_base = {}


def preset_mask(kind, h, w, cy, cx, scale):
    """Soft mask of a preset tree / pole / vehicle shadow centred at (cy, cx), scaled by `scale`.
    The shape is drawn once per kind with a fixed seed (data/shadows.py shapes), then moved and scaled."""
    key = (kind, h, w)
    if key not in _base:
        rng = np.random.default_rng({"tree": 11, "pole": 4, "vehicle": 7}[kind])
        while True:
            hard, blur = SHAPES[kind](rng, h, w, h / 2, w / 2)
            if kind != "pole" or hard.mean() < 0.2:  # pole: keep the thin band, not the overpass variant
                break
        _base[key] = np.clip(gaussian_filter(hard, blur), 0, 1)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    sy, sx = (yy - cy) / scale + h / 2, (xx - cx) / scale + w / 2
    return np.clip(map_coordinates(_base[key], [sy, sx], order=1, mode="constant", cval=0.0), 0, 1)


def brush_mask(layer_rgba, h, w):
    """ImageEditor brush layer (H, W, 4) -> soft mask: painted pixels, edges softened like the renderer's."""
    a = layer_rgba[..., 3] if layer_rgba.ndim == 3 and layer_rgba.shape[2] == 4 else layer_rgba.max(-1)
    m = (np.asarray(Image.fromarray((a > 0).astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 0).astype(np.float64)
    return np.clip(gaussian_filter(m, 2.5), 0, 1)


def cast(clean_u8, mask, k):
    """Eq. 1 in linear RGB; slightly bluer shadow as in the renderer (skylight)."""
    kv = np.array([k, k, min(1.0, k + 0.05)])
    return to_u8(apply_shadow(to_f(clean_u8), mask, kv))


# ------------------------------------------------------------------ models
def _fresh_model_pkg():
    """SILT and UFLDv2 both ship top-level `model` / `utils` packages; drop the cached ones before loading the other."""
    for k in [k for k in sys.modules if k.split(".")[0] in ("model", "utils", "configs")]:
        del sys.modules[k]


def _front(path):
    while path in sys.path:
        sys.path.remove(path)
    sys.path.insert(0, path)


class Engine:
    def __init__(self, device="cuda"):
        self.device = device
        self._m = {}

    def _net(self, run):
        if run not in self._m:
            from osr.model import build_cfg
            ck = torch.load(os.path.join(ROOT, "runs", run, "last.pt"), map_location=self.device, weights_only=False)
            net = build_cfg(ck["cfg"]).to(self.device).eval()
            net.load_state_dict(ck["model"])
            self._m[run] = net
        return self._m[run]

    @property
    def yolop(self):
        if "yolop" not in self._m:
            from eval.yolop_wrapper import YOLOP
            self._m["yolop"] = YOLOP(self.device)
        return self._m["yolop"]

    @property
    def silt(self):
        if "silt" not in self._m:
            _fresh_model_pkg()
            from eval import silt_wrapper as S
            _front(S.SILT_DIR)
            self._m["silt"] = S.SILT(self.device)
        return self._m["silt"]

    @property
    def ufld(self):
        if "ufld" not in self._m:
            _fresh_model_pkg()
            from eval import ufld_wrapper as U
            from eval.silt_wrapper import SILT_DIR
            # UFLDv2's utils/ has no __init__.py, so SILT's utils.py would win from anywhere on the path
            saved = list(sys.path)
            sys.path[:] = [p for p in sys.path if p != SILT_DIR]
            _front(U.REPO)
            try:
                self._m["ufld"] = U.UFLDv2(self.device)
            finally:
                sys.path[:] = saved
                _fresh_model_pkg()
        return self._m["ufld"]

    def warm(self):
        z = np.zeros((360, 640, 3), np.uint8)
        self.remove(z, np.zeros((360, 640)))
        self.remove(z, np.zeros((360, 640)), run=REAL_RUN)
        self.yolop(z)
        self.silt(to_f(z))
        self.ufld(np.zeros((590, 1640, 3), np.uint8))

    @torch.no_grad()
    def remove(self, img_u8, mask, run=OURS_RUN):
        """-> (output uint8, milliseconds for the model alone, synchronised)."""
        net = self._net(run)
        x = torch.from_numpy(to_f(img_u8).transpose(2, 0, 1)).float()[None].to(self.device)
        m = torch.from_numpy(np.asarray(mask, np.float32))[None, None].to(self.device)
        torch.cuda.synchronize()
        t = time.perf_counter()
        y = net(x, m).clamp(0, 1)
        torch.cuda.synchronize()
        ms = 1000 * (time.perf_counter() - t)
        return to_u8(y[0].permute(1, 2, 0).cpu().numpy()), ms

    def detect(self, img_u8):
        return self.yolop(img_u8)["det_op"]

    def road_shadow_map(self, img_u8, hood_row=None):
        """-> (road-only shadow map, YOLOP output); see road_shadow_steps."""
        st = self.road_shadow_steps(img_u8, hood_row)
        return st["map"], st["yolop"]

    def road_shadow_steps(self, img_u8, hood_row=None):
        """Road-only shadow map v2 (scripts/road_masks.py): SILT x road (drivable area grown 25 px, no vehicle boxes,
        above the hood), shadow components > 0.5% of the image. -> dict(silt, road, map, yolop, coverage)."""
        o = self.yolop(img_u8)
        with torch.autocast("cuda", dtype=torch.float16):  # demo only: 2x faster, same map (IoU 0.9996 on a test frame)
            silt = self.silt(to_f(img_u8)).astype(np.float64)
        keep = road_keep(o["drivable"], o["det_op"], hood_row)
        m, st = road_map_v2(silt, keep)
        return {"silt": silt, "road": keep, "map": m, "yolop": o, **st}


def shadow_errors(det, ref, mask):
    """Indices of phantom detections and of missed reference vehicles (definitions of eval/det_metrics.py)."""
    det_b, ref_b = det[:, :4], ref[:, :4]
    ph = np.zeros(len(det_b), bool)
    if len(det_b):
        mx = D.box_iou(det_b, ref_b).max(axis=1) if len(ref_b) else np.zeros(len(det_b))
        ph = (mx < 0.3) & (D.shadow_fraction(det_b, mask) > 0.5)
    _, matched = D.match_greedy(det_b, det[:, 4], ref_b, 0.5)
    missed = (D.shadow_fraction(ref_b, mask) > 0.5) & ~matched if len(ref_b) else np.zeros(0, bool)
    return ph, missed


def draw_dets(img_u8, det, ref, mask, scale=1.0, width=3):
    """Boxes: normal detections blue, phantoms red (filled tint), missed reference cars dashed amber."""
    ph, missed = shadow_errors(det, ref, mask)
    im = Image.fromarray(img_u8).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    for b, p in zip(det[:, :4] * scale, ph):
        if p:
            d.rectangle(list(b), fill=RED + (60,), outline=RED + (255,), width=width + 1)
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2  # ring so that small phantoms are easy to spot
            r = max(22.0, 0.75 * float(np.hypot(b[2] - b[0], b[3] - b[1])))
            d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=RED + (230,), width=3)
        else:
            d.rectangle(list(b), outline=BLUE + (255,), width=width)
    for b in ref[missed][:, :4] * scale:
        x1, y1, x2, y2 = b
        step = 10
        for x in np.arange(x1, x2, 2 * step):
            d.line([(x, y1), (min(x + step, x2), y1)], fill=AMBER + (255,), width=width)
            d.line([(x, y2), (min(x + step, x2), y2)], fill=AMBER + (255,), width=width)
        for y in np.arange(y1, y2, 2 * step):
            d.line([(x1, y), (x1, min(y + step, y2))], fill=AMBER + (255,), width=width)
            d.line([(x2, y), (x2, min(y + step, y2))], fill=AMBER + (255,), width=width)
    return np.asarray(Image.alpha_composite(im, ov).convert("RGB")), int(ph.sum()), int(missed.sum())


def psnr_in(pred_u8, clean_u8, mask):
    r = mask >= 0.5
    return psnr(to_f(pred_u8), to_f(clean_u8), r) if r.any() else float("nan")


# ------------------------------------------------------------------ spectra
def window_at(y, x, h, w, win=32):
    y0 = int(np.clip(y - win // 2, 0, h - win)) // 1
    x0 = int(np.clip(x - win // 2, 0, w - win)) // 1
    return y0, x0


def spectrum_panel(images, labels, y, x, win=32, cell=150):
    """Log amplitude of the 32x32 window (luminance, centred FFT) for each image; one shared colour scale."""
    h, w = images[0].shape[:2]
    y0, x0 = window_at(y, x, h, w, win)
    amps, crops = [], []
    for im in images:
        g = to_f(im[y0:y0 + win, x0:x0 + win]) @ np.array([0.299, 0.587, 0.114])
        amps.append(np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(g)))))
        crops.append(im[y0:y0 + win, x0:x0 + win])
    lo, hi = min(a.min() for a in amps), max(a.max() for a in amps)
    import matplotlib
    cmap = matplotlib.colormaps["viridis"]
    pad, top = 14, 58
    W = len(images) * cell + (len(images) + 1) * pad
    H = top + 2 * cell + 3 * pad + 20
    canvas = Image.new("RGB", (W, H), WHITE)
    d = ImageDraw.Draw(canvas)
    f = font(15)
    d.text((pad, 6), "32×32 window: amplitude spectrum", fill=(27, 31, 36), font=font(17))
    for i, (a, c, lab) in enumerate(zip(amps, crops, labels)):
        xo = pad + i * (cell + pad)
        d.text((xo, 34), lab, fill=(40, 40, 40), font=f)
        canvas.paste(Image.fromarray(c).resize((cell, cell), Image.NEAREST), (xo, top))
        rgb = to_u8(cmap((a - lo) / (hi - lo + 1e-9))[..., :3])
        canvas.paste(Image.fromarray(rgb).resize((cell, cell), Image.NEAREST), (xo, top + cell + pad))
    d.text((pad, H - 22), "top: the 32×32 window   bottom: log amplitude spectrum (shared scale)", fill=(110, 110, 110), font=font(12))
    return np.asarray(canvas), (y0, x0)


def mark_window(img_u8, y0, x0, win=32, color=AMBER):
    im = Image.fromarray(img_u8).copy()
    ImageDraw.Draw(im).rectangle([x0, y0, x0 + win - 1, y0 + win - 1], outline=color, width=2)
    return np.asarray(im)


def change_map(before_u8, after_u8, vmax=40.0, cmap="magma"):
    """'What changed': brightness change (luma, 0-255 levels) from before to after, on a fixed colour scale
    0 .. vmax levels (same scale for every frame), with a colour bar. Darkening shows as 0."""
    import matplotlib
    lum = lambda a: a.astype(np.float64) @ np.array([0.299, 0.587, 0.114])
    d = np.clip((lum(after_u8) - lum(before_u8)) / vmax, 0, 1)
    rgb = to_u8(matplotlib.colormaps[cmap](d)[..., :3])
    H, W = rgb.shape[:2]
    bar_h = 34
    canvas = Image.new("RGB", (W, H + bar_h), WHITE)
    canvas.paste(Image.fromarray(rgb), (0, 0))
    ramp = to_u8(matplotlib.colormaps[cmap](np.linspace(0, 1, 240))[None, :, :3].repeat(12, 0))
    x0 = W - 240 - 70
    canvas.paste(Image.fromarray(ramp), (x0, H + 11))
    dr = ImageDraw.Draw(canvas)
    f = font(14)
    dr.text((x0 - 18, H + 9), "0", fill=(60, 60, 60), font=f)
    dr.text((x0 + 246, H + 9), f"+{vmax:.0f}", fill=(60, 60, 60), font=f)
    dr.text((10, H + 9), "Brightness added (fixed scale)", fill=(60, 60, 60), font=f)
    return np.asarray(canvas)


def shade_mask(img_u8, mask, color=(43, 123, 214), alpha=0.45):
    m = (mask >= 0.5)[..., None]
    out = img_u8.astype(np.float64)
    out = np.where(m, out * (1 - alpha) + np.array(color) * alpha, out)
    return out.astype(np.uint8)


# ------------------------------------------------------------------ drive (real CULane frames)
def seq_frames():
    return [l.split()[0].lstrip("/") for l in open(SEQ) if l.strip()]


def draw_lanes(img_u8, lanes, scale, color=GREEN, width=5):
    im = Image.fromarray(img_u8).copy()
    d = ImageDraw.Draw(im)
    for l in lanes:
        pts = [(float(x) * scale, float(y) * scale) for x, y in l]
        if len(pts) > 1:
            d.line(pts, fill=color, width=width, joint="curve")
    return np.asarray(im)


class Drive:
    """One CULane frame: road-only SILT map -> mask-robust Ours (half resolution, correction upsampled)
    -> UFLDv2 lanes on the full frame + YOLOP boxes. Returns the raw and processed panels at half size."""

    def __init__(self, eng):
        self.eng = eng
        self.hood = None

    def frame(self, rel, remove=True):
        full = np.asarray(Image.open(os.path.join(CUL, rel)).convert("RGB"))
        H, W = full.shape[:2]
        small = np.asarray(Image.fromarray(full).resize((W // 2, H // 2), Image.BOX))
        if self.hood is None:
            from scripts.road_masks import hood_mask
            hm = hood_mask(rel, small.shape[:2])
            self.hood = int(np.argmax(hm.any(1))) if hm.any() else small.shape[0]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        raw_lanes = self.eng.ufld(full)
        if remove:
            m, o_raw = self.eng.road_shadow_map(small, self.hood)
            if (m >= 0.5).any():
                y, _ = self.eng.remove(small, m, run=REAL_RUN)
                dev = self.eng.device
                corr = torch.from_numpy(y.astype(np.float32) - small.astype(np.float32)).permute(2, 0, 1)[None].to(dev)
                up = torch.nn.functional.interpolate(corr, size=(H, W), mode="bilinear", align_corners=False)
                f = torch.from_numpy(full).to(dev).permute(2, 0, 1)[None].float() + up
                out_full = f.clamp(0, 255).round().byte()[0].permute(1, 2, 0).cpu().numpy()
            else:
                out_full = full
            out_small = np.asarray(Image.fromarray(out_full).resize((W // 2, H // 2), Image.BOX))
            det_out = self.eng.detect(out_small)
            out_lanes = self.eng.ufld(out_full)
        else:
            o_raw = self.eng.yolop(small)
            m = np.zeros(small.shape[:2])
            out_small, det_out, out_lanes = small, o_raw["det_op"], raw_lanes
        torch.cuda.synchronize()
        ms = 1000 * (time.perf_counter() - t0)
        raw_p = draw_lanes(small, raw_lanes, 0.5)
        raw_p = boxes_only(raw_p, o_raw["det_op"])
        out_p = draw_lanes(out_small, out_lanes, 0.5)
        out_p = boxes_only(out_p, det_out)
        return raw_p, out_p, m, ms


def boxes_only(img_u8, det, color=BLUE, width=3):
    im = Image.fromarray(img_u8).copy()
    d = ImageDraw.Draw(im)
    for b in det[:, :4]:
        d.rectangle(list(b), outline=color, width=width)
    return np.asarray(im)


def label(img_u8, text, size=22, pos="tl", fill=WHITE, bg=(20, 20, 20, 150)):
    im = Image.fromarray(img_u8).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    f = font(size)
    tw, th = d.textbbox((0, 0), text, font=f)[2:]
    x = 10 if pos.endswith("l") else im.width - tw - 26
    y = 10
    d.rounded_rectangle([x, y, x + tw + 16, y + th + 12], radius=8, fill=bg)
    d.text((x + 8, y + 5), text, fill=fill, font=f)
    return np.asarray(Image.alpha_composite(im, ov).convert("RGB"))
