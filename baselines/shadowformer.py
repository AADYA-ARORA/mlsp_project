"""B3: pretrained ShadowFormer (GuoLanqing/ShadowFormer), ISTD+ release weights.

Mirrors the repo's test.py: ShadowFormer(embed_dim=32, win_size=10, linear/leff) (the
release checkpoint loads strictly with these), image in [0, 1] RGB + binary mask, reflect
padding to a multiple of 8 * win_size = 80, run at native resolution, clamp to [0, 1], crop.
ISTD+ images are 640x480, so our 640x360 frames are already at the expected scale; they
are fed as they are (padded to 640x400). The soft mask is binarised at 0.5, like every
other method's region definition.
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "weights", "ShadowFormer"))
WEIGHTS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "weights", "shadowformer_istdplus.pth"))
WIN = 10


class ShadowFormerB3:
    def __init__(self, device="cuda", weights=WEIGHTS):
        if REPO not in sys.path:
            sys.path.insert(0, REPO)
        from model import ShadowFormer  # noqa
        self.net = ShadowFormer(img_size=320, embed_dim=32, win_size=WIN, token_projection="linear", token_mlp="leff")
        sd = torch.load(weights, map_location="cpu", weights_only=False)["state_dict"]
        sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
        self.net.load_state_dict(sd, strict=True)
        self.net.to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, img, mask):
        """img (H, W, 3) float [0, 1] RGB, mask (H, W) soft -> (H, W, 3) float [0, 1]."""
        x = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).float()[None].to(self.device)
        m = torch.from_numpy((np.asarray(mask) >= 0.5).astype(np.float32))[None, None].to(self.device)
        h, w = x.shape[2:]
        mult = 8 * WIN
        ph, pw = (-h) % mult, (-w) % mult
        x = F.pad(x, (0, pw, 0, ph), "reflect")
        m = F.pad(m, (0, pw, 0, ph), "reflect")
        y = self.net(x, m).clamp(0, 1)[..., :h, :w]
        return y[0].permute(1, 2, 0).cpu().numpy().astype(np.float64)
