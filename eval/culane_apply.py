"""Apply a de-shadowing method to CULane images with estimated masks (no GT masks exist).

Each 1640x590 frame is processed at half resolution (820x295, about the scale of our 640x360 BDD
frames); the mask is estimated there (eval/shadow_mask.py); the method's correction (output - input)
is upsampled bilinearly and added to the full-resolution frame, so untouched pixels stay bit-exact.
Outputs: runs/culane_out/<tag>/<rel>.png (+ masks in runs/culane_out/_masks/<mask_tag>/<rel>.png).
Then: python -m eval.run_culane --img_root runs/culane_out/<tag> --img_ext png --method <tag> ...

Usage: python -m eval.culane_apply --list data/splits/culane_shadow_300.txt --method ckpt --ckpt ... --tag A3_s0
       [--mask yolo_excl]  (S13: estimated mask minus YOLOP vehicle boxes)
       [--mask silt]       (R3a: pretrained SILT detector, rows above ROI_TOP set to 0, blurred sigma 2)
       [--mask det:<run>]  (R3b: the mask head of a joint model, runs/<run>/last.pt)
       Joint models (self-masking) ignore --mask and are applied to every frame.
       [--src_root runs/culane_synth/shadow --src_ext png --mask_dir runs/culane_synth/mask]  (controlled test)
"""
import argparse
import os

import numpy as np
from PIL import Image

from eval.run_synth import load_method
from eval.shadow_mask import estimate_mask

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CULANE = os.path.join(ROOT, "data", "raw", "culane")
OUT = os.path.join(ROOT, "runs", "culane_out")


def vehicle_exclusion(yolop, img):
    o = yolop(np.round(img * 255).astype(np.uint8))
    ex = np.zeros(img.shape[:2], bool)
    for x1, y1, x2, y2 in o["det_op"][:, :4].astype(int):
        ex[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)] = True
    return ex


_det = {}


def other_mask(small, mask_mode, device="cuda"):
    """Masks from learned detectors (cached model per mode)."""
    import torch
    from scipy.ndimage import gaussian_filter
    from eval.shadow_mask import ROI_TOP
    if mask_mode not in _det:
        if mask_mode == "silt":
            from eval.silt_wrapper import SILT
            _det[mask_mode] = SILT(device)
        else:
            from osr.model import build_cfg
            ck = torch.load(os.path.join(ROOT, "runs", mask_mode.split(":", 1)[1], "last.pt"), map_location=device,
                            weights_only=False)
            net = build_cfg(ck["cfg"]).to(device).eval()
            net.load_state_dict(ck["model"])

            @torch.no_grad()
            def f(x):
                t = torch.from_numpy(x.transpose(2, 0, 1)).float()[None].to(device)
                return torch.sigmoid(net.mask_logits(t))[0, 0].cpu().numpy().astype(np.float64)
            _det[mask_mode] = f
    if mask_mode == "silt":
        p = _det[mask_mode](small)
        p[: int(ROI_TOP * small.shape[0])] = 0
        return np.clip(gaussian_filter(p, 2.0), 0, 1)
    return _det[mask_mode](small)


def get_mask(small, rel, mask_mode, yolop=None):
    p = os.path.join(OUT, "_masks", mask_mode.replace(":", "_"), rel[:-3] + "png")
    if os.path.exists(p):
        return np.asarray(Image.open(p)) / 255.0
    if mask_mode == "silt" or mask_mode.startswith("det:"):
        m = other_mask(small, mask_mode)
    else:
        ex = vehicle_exclusion(yolop, small) if mask_mode == "yolo_excl" else None
        m = estimate_mask(small, exclude=ex)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = f"{p}.{os.getpid()}.tmp.png"  # several jobs may cache the same mask at once
    Image.fromarray(np.round(m * 255).astype(np.uint8)).save(tmp)
    os.replace(tmp, p)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--beta", type=float, default=0.05)
    ap.add_argument("--mask", default="est")
    ap.add_argument("--src_root", default=CULANE, help="input frames (default: raw CULane)")
    ap.add_argument("--src_ext", default="jpg")
    ap.add_argument("--mask_dir", default=None, help="known full-res masks <rel>.png (eval/culane_synth.py)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--masks_only", action="store_true", help="only compute and cache the masks")
    a = ap.parse_args()
    names = [l.split()[0].lstrip("/") for l in open(a.list) if l.strip()]
    if a.masks_only:
        for rel in names:
            full = Image.open(os.path.join(a.src_root, rel[:-3] + a.src_ext)).convert("RGB")
            small = np.asarray(full.resize((full.width // 2, full.height // 2), Image.BOX), dtype=np.float64) / 255.0
            get_mask(small, rel, a.mask)
        print("masks done", a.mask, len(names))
        return
    f = None
    yolop = None
    for i, rel in enumerate(names):
        op = os.path.join(OUT, a.tag, rel[:-3] + "png")
        if os.path.exists(op):
            continue
        if f is None:
            f = load_method(a, a.device)
            if a.mask == "yolo_excl":
                from eval.yolop_wrapper import YOLOP
                yolop = YOLOP(device=a.device)
        full = np.asarray(Image.open(os.path.join(a.src_root, rel[:-3] + a.src_ext)).convert("RGB"), dtype=np.float64) / 255.0
        H, W = full.shape[:2]
        small = np.asarray(Image.fromarray(np.round(full * 255).astype(np.uint8)).resize((W // 2, H // 2), Image.BOX),
                           dtype=np.float64) / 255.0
        if getattr(f, "self_mask", False):
            m = np.ones(small.shape[:2])  # unused: the model predicts its own mask
        elif a.mask_dir:
            m = np.asarray(Image.open(os.path.join(a.mask_dir, rel[:-3] + "png")).resize((W // 2, H // 2), Image.BOX)) / 255.0
        else:
            m = get_mask(small, rel, a.mask, yolop)
        if (m >= 0.5).any():
            corr = f(small, m) - small
            up = np.stack([np.asarray(Image.fromarray(corr[..., c].astype(np.float32)).resize((W, H), Image.BILINEAR))
                           for c in range(3)], -1)
            out = np.clip(full + up, 0, 1)
        else:
            out = full
        os.makedirs(os.path.dirname(op), exist_ok=True)
        Image.fromarray(np.round(out * 255).astype(np.uint8)).save(op + ".tmp.png")
        os.replace(op + ".tmp.png", op)
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(names)}", flush=True)
    print("done", a.tag, len(names))


if __name__ == "__main__":
    main()
