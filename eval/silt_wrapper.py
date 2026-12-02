"""Pretrained shadow detector for real images (round 2, R3a): SILT (Yang et al., ICCV 2023),
PVTv2-B5 backbone trained on SBU (README BER 4.19). Code: github.com/Cralence/SILT (weights/SILT);
checkpoint: Google Drive id 1CvO6xoXdUw72xGFyhHfroi4LjGyEjBKD -> weights/silt_dl/silt_sbu_pvtb5.ckpt.

Inference follows SILT's infer.py (512x512 input, global + 2x2 crop ensemble, filter 0.1), but returns
the probability map resized to the input size; thresholding/softening is done by the caller.
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SILT_DIR = os.path.join(ROOT, "weights", "SILT")
CKPT = os.path.join(ROOT, "weights", "silt_dl", "silt_sbu_pvtb5.ckpt")
RES, CROP, FILTER = 512, 2, 0.1


class SILT:
    def __init__(self, device="cuda"):
        sys.path.insert(0, SILT_DIR)
        from model.network import Network
        ck = torch.load(CKPT, map_location="cpu", weights_only=False)
        cfg = ck["configs"]["training_config"]
        self.net = Network(input_resolution=cfg["data"]["resolution"], backbone=cfg["backbone"])
        self.net.load_state_dict(ck["state_dict"])
        self.net = self.net.to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, img):
        """img (H, W, 3) float sRGB [0, 1] -> shadow probability (H, W) in [0, 1]."""
        H, W = img.shape[:2]
        x = torch.from_numpy(img.transpose(2, 0, 1)).float()[None].to(self.device)
        x = F.interpolate(x, (RES, RES), mode="bilinear", align_corners=False, antialias=True)
        L = RES // CROP
        parts = [F.interpolate(x[:, :, i * L:(i + 1) * L, j * L:(j + 1) * L], (RES, RES), mode="bilinear",
                               align_corners=False) for i in range(CROP) for j in range(CROP)]
        res = self.net(torch.cat(parts + [x], 0))
        glob = res[-1:]
        loc_small = F.interpolate(res[:-1], (L, L), mode="bilinear", align_corners=False)
        loc = torch.zeros_like(glob)
        for i in range(CROP):
            for j in range(CROP):
                loc[:, :, i * L:(i + 1) * L, j * L:(j + 1) * L] = loc_small[i * CROP + j]
        p = torch.maximum(glob, loc * (glob > FILTER).float())
        p = F.interpolate(p, (H, W), mode="bilinear", align_corners=False)
        return p[0, 0].clamp(0, 1).cpu().numpy().astype(np.float64)
