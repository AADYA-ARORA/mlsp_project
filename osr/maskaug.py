"""Mask-robust training (round 2): degrade the input mask so the model stops relying on a perfect one.

Per training sample (decisions drawn from the training generator, so runs stay reproducible):
- with prob. p_est: use the brightness-rule estimated mask of that crop (eval/shadow_mask.py, as on CULane);
- else with prob. p_deg: one random morphology (erode or dilate the hard mask by r ~ U{1..15} px, or none),
  then with prob. 0.5 flip blobs of smooth noise (false positives / holes), then a blur sigma ~ U(0.5, 4);
- otherwise the exact mask.
The loss always uses the clean target, so a wrong mask teaches the model to fix only real shadows.
"""
import torch
import torch.nn.functional as F


def _blur(m, sigma):
    r = max(1, int(3 * sigma))
    x = torch.arange(-r, r + 1, device=m.device, dtype=m.dtype)
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    m = F.conv2d(F.pad(m, (r, r, 0, 0), mode="replicate"), g.view(1, 1, 1, -1))
    return F.conv2d(F.pad(m, (0, 0, r, r), mode="replicate"), g.view(1, 1, -1, 1))


def _u(gen, a=0.0, b=1.0):
    return a + (b - a) * torch.rand(1, generator=gen).item()


def augment(m, est, gen, p_est=0.2, p_deg=0.6):
    """m, est: (B, 1, H, W) in [0, 1] (est may be None) -> degraded masks (B, 1, H, W)."""
    out = m.clone()
    H, W = m.shape[-2:]
    for i in range(m.shape[0]):
        u = _u(gen)
        if est is not None and u < p_est:
            out[i] = est[i]
            continue
        if u >= p_est + p_deg:
            continue
        hard = (m[i:i + 1] >= 0.5).float()
        op = int(torch.randint(0, 3, (1,), generator=gen))
        r = int(torch.randint(1, 16, (1,), generator=gen))
        if op == 1:
            hard = F.max_pool2d(hard, 2 * r + 1, 1, r)
        elif op == 2:
            hard = 1 - F.max_pool2d(1 - hard, 2 * r + 1, 1, r)
        if _u(gen) < 0.5:
            n = torch.randn(1, 1, 12, 12, generator=gen).to(m.device)
            n = F.interpolate(n, size=(H, W), mode="bicubic", align_corners=False)
            n = n / (n.std() + 1e-6)
            flip = (n.abs() > _u(gen, 1.3, 2.2)).float()
            hard = hard * (1 - flip) + (1 - hard) * flip
        out[i] = _blur(hard, _u(gen, 0.5, 4.0))[0].clamp(0, 1)
    return out
