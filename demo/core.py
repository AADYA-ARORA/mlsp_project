"""Models and processing for the live demo (demo/app.py). No UI code here.

Real dash-cam frames (CULane shadow category). The shadow map is found automatically: the SILT shadow detector,
restricted to the road (YOLOP drivable area, grown 6 px, minus vehicle boxes and the car's hood). Our mask-robust
model (A2, 50k iterations, trained with imperfect maps) then removes the shadow. UFLDv2 finds lanes, YOLOP cars.
"""
import os
import sys
import time

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_dilation, gaussian_filter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

OURS_RUN = "R2v12c_A2_50k_lr4e-4_s0"
ROBUST_RUN = "R2augv12c_A2_50k_lr4e-4_s0"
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


# Gallery frames: CULane shadow-test frames, not from the Drive clip. Candidates: road-only shadow map 4-30% of the
# frame, detector map < 60%, one per video (45 frames, from STATS); these 8 were picked by eye as the ones with
# clearly visible shadow edges on a lit road (trees, overpasses). Underpasses, where the whole road is dark, are left out.
EXAMPLES = ["driver_100_30frame/05251502_0428.MP4/02280.jpg", "driver_193_90frame/06051129_0637.MP4/04590.jpg",
            "driver_37_30frame/05181432_0203.MP4/01080.jpg", "driver_193_90frame/06061001_0834.MP4/00180.jpg",
            "driver_100_30frame/05251423_0415.MP4/00030.jpg", "driver_100_30frame/05251459_0427.MP4/04890.jpg",
            "driver_100_30frame/05251312_0398.MP4/02550.jpg", "driver_37_30frame/05191535_0475.MP4/00785.jpg"]


def example_frames(n=8):
    return EXAMPLES[:n]


def culane_half(rel):
    """A CULane frame at half resolution (820x295) and the row where the car's hood starts (None if no hood)."""
    from scripts.road_masks import hood_mask
    full = Image.open(os.path.join(CUL, rel)).convert("RGB")
    small = np.asarray(full.resize((full.width // 2, full.height // 2), Image.BOX))
    hm = hood_mask(rel, small.shape[:2])
    return small, (int(np.argmax(hm.any(1))) if hm.any() else None)


def fit_640(img_u8):
    """Uploaded photos: resize to 640 px wide, height rounded to a multiple of 8."""
    im = Image.fromarray(img_u8).convert("RGB")
    w, h = im.size
    nh = max(64, int(round(h * 640 / w / 8)) * 8)
    return np.asarray(im.resize((640, nh), Image.BICUBIC))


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
        self.remove(z, np.zeros((360, 640)), robust=True)
        self.yolop(z)
        self.silt(to_f(z))
        self.ufld(np.zeros((590, 1640, 3), np.uint8))

    @torch.no_grad()
    def remove(self, img_u8, mask, robust=False):
        """-> (output uint8, milliseconds for the model alone, synchronised)."""
        net = self._net(ROBUST_RUN if robust else OURS_RUN)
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
        """Road-only shadow map: SILT x dilated YOLOP drivable area x no vehicle boxes (scripts/road_masks.py),
        cut at the car's hood row. -> dict(silt, road, map, yolop)."""
        o = self.yolop(img_u8)
        with torch.autocast("cuda", dtype=torch.float16):  # demo only: 2x faster, same map (IoU 0.9996 on a test frame)
            silt = self.silt(to_f(img_u8))
        H, W = silt.shape
        road = binary_dilation(o["drivable"], iterations=6)
        if hood_row is not None:
            road[hood_row:] = False
        veh = np.zeros((H, W), bool)
        for x1, y1, x2, y2 in o["det_op"][:, :4].astype(int):
            veh[max(y1 - 4, 0):max(y2 + 4, 0), max(x1 - 4, 0):max(x2 + 4, 0)] = True
        keep = road & ~veh
        return {"silt": silt, "road": keep, "map": np.clip(silt * gaussian_filter(keep.astype(np.float64), 1.5), 0, 1), "yolop": o}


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
                y, _ = self.eng.remove(small, m, robust=True)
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
