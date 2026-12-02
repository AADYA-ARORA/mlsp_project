"""Training loss: L1(Y, C) + 0.05 L1(|FY|, |FC|) + 0.01 mean(1 - cos dphi) + 0.1 (1 - SSIM)."""
import torch
import torch.nn.functional as F

W_AMP, W_PHASE, W_SSIM = 0.05, 0.01, 0.1


def _gauss(sigma=1.5, size=11, device="cpu"):
    x = torch.arange(size, device=device, dtype=torch.float32) - size // 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def ssim(x, y, c1=0.01 ** 2, c2=0.03 ** 2):
    C = x.shape[1]
    w = _gauss(device=x.device).expand(C, 1, 11, 11)
    f = lambda a: F.conv2d(a, w, padding=5, groups=C)
    mx, my = f(x), f(y)
    sxx, syy, sxy = f(x * x) - mx ** 2, f(y * y) - my ** 2, f(x * y) - mx * my
    return (((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (sxx + syy + c2))).mean()


def osr_loss(pred, target):
    Fp, Ft = torch.fft.rfft2(pred.float(), norm="ortho"), torch.fft.rfft2(target.float(), norm="ortho")
    l1 = F.l1_loss(pred, target)
    amp = F.l1_loss(Fp.abs(), Ft.abs())
    phase = (1 - torch.cos(torch.angle(Fp) - torch.angle(Ft))).mean()
    s = ssim(pred, target)
    total = l1 + W_AMP * amp + W_PHASE * phase + W_SSIM * (1 - s)
    return total, dict(l1=l1.item(), amp=amp.item(), phase=phase.item(), ssim=s.item())
