"""OSR U-Net with windowed Fourier blocks (A3) and its ablations (A1 spatial only, A2 amplitude only).

Block = spatial branch (two 3x3 convs) || frequency branch, concatenated, mixed by a 1x1 conv,
added back as a residual. Frequency branch: split the feature map into non-overlapping
win x win windows (zero padding at the border; win=0 means one global window), rfft2 per channel,
F' = F * exp(f_A + i g_P), where f_A and g_P are small 1x1-conv nets on [log(1+|F|), mask mean of
the window], bounded to +-3 and +-pi/4 by tanh, with zero-initialised last layers (identity at
start); then irfft2. Input = RGB + mask (4 channels); output = RGB correction added to the input.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

AMP_BOUND = 3.0
PHASE_BOUND = math.pi / 4
HIDDEN_MULT = 1.5
# Widths chosen so A1/A2 match A3's ~1.85M parameters (A1, A2 have no f_A / g_P nets to pay for).
VARIANTS = {"A3": ("full", (24, 48, 96, 192)), "A2": ("amp", (25, 50, 100, 200)), "A1": ("spatial", (27, 54, 108, 216))}


def _zero(m):
    nn.init.zeros_(m.weight)
    nn.init.zeros_(m.bias)
    return m


class FreqBranch(nn.Module):
    def __init__(self, c, win=32, hidden=None, phase=True, overlap=False):
        super().__init__()
        hidden = hidden or int(round(HIDDEN_MULT * c))
        self.win, self.phase, self.overlap = win, phase, overlap
        self.f_a = nn.Sequential(nn.Conv2d(c + 1, hidden, 1), nn.GELU(), _zero(nn.Conv2d(hidden, c, 1)))
        self.g_p = nn.Sequential(nn.Conv2d(c + 1, hidden, 1), nn.GELU(), _zero(nn.Conv2d(hidden, c, 1))) if phase else None

    def _edit(self, xw, mw):
        """xw (N, C, h, w) windows, mw (N, 1, 1, 1) window mask means -> edited windows."""
        Fx = torch.fft.rfft2(xw.float(), norm="ortho")
        feat = torch.cat([torch.log1p(Fx.abs()), mw.expand(-1, 1, *Fx.shape[-2:])], 1)
        a = AMP_BOUND * torch.tanh(self.f_a(feat))
        if self.g_p is not None:
            Fx = Fx * torch.polar(torch.exp(a), PHASE_BOUND * torch.tanh(self.g_p(feat)))
        else:
            Fx = Fx * torch.exp(a)
        return torch.fft.irfft2(Fx, s=xw.shape[-2:], norm="ortho").to(xw.dtype)

    def _forward_overlap(self, x, m):
        """50%-overlap windows with a sqrt-Hann (sine) window at analysis and synthesis, overlap-added
        and normalised by the summed squared window (S14: removes window seams)."""
        B, C, H, W = x.shape
        w, st = self.win, self.win // 2
        pad = (st, st + (-(W + 2 * st - w)) % st, st, st + (-(H + 2 * st - w)) % st)
        xp, mp = F.pad(x, pad), F.pad(m, pad)
        Hp, Wp = xp.shape[2:]
        n = torch.arange(w, device=x.device, dtype=x.dtype)
        s1 = torch.sin(math.pi * (n + 0.5) / w)
        win2d = (s1[:, None] * s1[None, :])
        cols = F.unfold(xp, w, stride=st)                       # (B, C*w*w, L)
        L = cols.shape[-1]
        xw = cols.view(B, C, w, w, L).permute(0, 4, 1, 2, 3).reshape(B * L, C, w, w) * win2d
        mw = F.unfold(mp, w, stride=st).mean(1).reshape(B * L, 1, 1, 1)
        yw = self._edit(xw, mw) * win2d
        y = F.fold(yw.reshape(B, L, C * w * w).permute(0, 2, 1), (Hp, Wp), w, stride=st)
        norm = F.fold((win2d ** 2).reshape(1, w * w, 1).expand(1, w * w, L), (Hp, Wp), w, stride=st)
        y = y / norm.clamp_min(1e-6)
        return y[:, :, pad[2]:pad[2] + H, pad[0]:pad[0] + W]

    def forward(self, x, m):
        if self.overlap and self.win:
            return self._forward_overlap(x, m)
        B, C, H, W = x.shape
        win_h, win_w = (self.win, self.win) if self.win else (H, W)
        ph, pw = (-H) % win_h, (-W) % win_w
        x = F.pad(x, (0, pw, 0, ph))
        m = F.pad(m, (0, pw, 0, ph))
        nh, nw = x.shape[2] // win_h, x.shape[3] // win_w
        # (B, C, nh, wh, nw, ww) -> (B*nh*nw, C, wh, ww)
        xw = x.view(B, C, nh, win_h, nw, win_w).permute(0, 2, 4, 1, 3, 5).reshape(-1, C, win_h, win_w)
        mw = F.adaptive_avg_pool2d(m, (nh, nw)).permute(0, 2, 3, 1).reshape(-1, 1, 1, 1)
        y = self._edit(xw, mw)
        y = y.view(B, nh, nw, C, win_h, win_w).permute(0, 3, 1, 4, 2, 5).reshape(B, C, nh * win_h, nw * win_w)
        return y[:, :, :H, :W]


class Block(nn.Module):
    def __init__(self, c, mode="full", win=32, overlap=False):
        super().__init__()
        self.spatial = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.GELU(), nn.Conv2d(c, c, 3, padding=1))
        self.freq = None if mode == "spatial" else FreqBranch(c, win, phase=(mode == "full"), overlap=overlap)
        self.mix = nn.Conv2d(c if self.freq is None else 2 * c, c, 1)

    def forward(self, x, m):
        s = self.spatial(x)
        if self.freq is not None:
            s = torch.cat([s, self.freq(x, F.interpolate(m, size=x.shape[2:], mode="bilinear", align_corners=False))], 1)
        return x + self.mix(F.gelu(s))


class OSRNet(nn.Module):
    """mode: 'full' (A3), 'amp' (A2, g_P = 0), 'spatial' (A1). widths: encoder (c1, c2, c3), bottleneck c4."""

    def __init__(self, mode="full", win=32, widths=(24, 48, 96, 192), blocks=(1, 1, 1, 1), overlap=False,
                 in_ch=4, out_ch=3, out_mode="add"):
        super().__init__()
        self.out_mode = out_mode
        c1, c2, c3, c4 = widths
        B = lambda c: Block(c, mode, win, overlap)
        self.in_ch = in_ch
        self.inc = nn.Conv2d(in_ch, c1, 3, padding=1)
        self.e1 = nn.ModuleList([B(c1) for _ in range(blocks[0])])
        self.d1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
        self.e2 = nn.ModuleList([B(c2) for _ in range(blocks[1])])
        self.d2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)
        self.e3 = nn.ModuleList([B(c3) for _ in range(blocks[2])])
        self.d3 = nn.Conv2d(c3, c4, 3, stride=2, padding=1)
        self.b = nn.ModuleList([B(c4) for _ in range(blocks[3])])
        self.u3 = nn.Conv2d(c4 + c3, c3, 1)
        self.x3 = nn.ModuleList([B(c3) for _ in range(blocks[2])])
        self.u2 = nn.Conv2d(c3 + c2, c2, 1)
        self.x2 = nn.ModuleList([B(c2) for _ in range(blocks[1])])
        self.u1 = nn.Conv2d(c2 + c1, c1, 1)
        self.x1 = nn.ModuleList([B(c1) for _ in range(blocks[0])])
        self.out = nn.Conv2d(c1, out_ch, 3, padding=1)

    @staticmethod
    def _run(blocks, x, m):
        for b in blocks:
            x = b(x, m)
        return x

    @staticmethod
    def _up(x, skip, conv):
        x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        return conv(torch.cat([x, skip], 1))

    def features(self, img, mask):
        x1 = self._run(self.e1, self.inc(torch.cat([img, mask], 1) if self.in_ch == 4 else img), mask)
        x2 = self._run(self.e2, self.d1(x1), mask)
        x3 = self._run(self.e3, self.d2(x2), mask)
        x4 = self._run(self.b, self.d3(x3), mask)
        y = self._run(self.x3, self._up(x4, x3, self.u3), mask)
        y = self._run(self.x2, self._up(y, x2, self.u2), mask)
        y = self._run(self.x1, self._up(y, x1, self.u1), mask)
        return self.out(y)

    def forward(self, img, mask):
        """img (B, 3, H, W) in [0, 1], mask (B, 1, H, W) in [0, 1] -> (B, 3, H, W).
        out_mode 'add': img + correction (sRGB). 'gain' (round 2): the head predicts a per-pixel, per-channel
        log-gain g (bounded to [-1, 3]) applied in linear RGB, Y = srgb(lin(img) * exp(g)) -- the inverse of
        Eq. 1 is exactly such a gain, 1 / (1 - M (1 - k))."""
        out = self.features(img, mask)
        if self.out_mode == "gain":
            g = -1.0 + 4.0 * torch.sigmoid(out - math.log(3.0))  # g = 0 when out = 0
            return lin2srgb(srgb2lin(img) * torch.exp(g))
        return img + out


def srgb2lin(x):
    x = x.clamp(0, 1)
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055).clamp_min(1e-6) ** 2.4)


def lin2srgb(x):
    x = x.clamp(0, 1)
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.clamp_min(1e-6) ** (1 / 2.4) - 0.055)


DET_WIDTHS = (16, 32, 64, 128)


class JointNet(nn.Module):
    """Joint detection + removal (round 2): a small spatial U-Net predicts the shadow mask from the
    image alone; the removal net (any variant) uses that mask. The external mask is ignored."""

    self_mask = True

    def __init__(self, removal):
        super().__init__()
        self.det = OSRNet("spatial", 32, DET_WIDTHS, in_ch=3, out_ch=1)
        self.rem = removal

    def mask_logits(self, img):
        return self.det.features(img, torch.zeros_like(img[:, :1]))

    def forward(self, img, mask=None):
        return self.rem(img, torch.sigmoid(self.mask_logits(img)))


def build(variant, win=32, overlap=False, widths=None, blocks=None, joint=False, out_mode="add"):
    mode, w0 = VARIANTS[variant]
    net = OSRNet(mode, win, tuple(widths or w0), tuple(blocks or (1, 1, 1, 1)), overlap=overlap, out_mode=out_mode)
    return JointNet(net) if joint else net


def build_cfg(cfg):
    return build(cfg["variant"], cfg.get("win", 32), cfg.get("overlap", False), cfg.get("widths"), cfg.get("blocks"),
                 cfg.get("joint", False), cfg.get("out_mode", "add"))


def n_params(m):
    return sum(p.numel() for p in m.parameters())
