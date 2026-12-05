"""Baseline B4: StableShadowRemoval (Xu et al., "Detail-Preserving Latent Diffusion for Stable Shadow
Removal", CVPR 2025; github.com/Hiahia1369/StableShadowRemoval), pretrained, mask-free.

Follows the authors' examples/text_to_image/inference.py: reflect-pad to a multiple of 16, image in
[-1, 1], empty prompt, 20 sampling steps, prediction_type 'sample', fp16, seed 1234, stage-2 VAE decoder
with encoder-feature injection (add_cfw) and DINOv2 features (add_dino) when the checkpoint's VAE config
says so. The input mask is ignored.

Needs the separate environment /mnt/store/aarora24/mlsp_shadow/venv_ssr (the authors' diffusers fork).
SD2 scheduler / text encoder / tokenizer come from the community mirror sd2-community/stable-diffusion-2
(the stabilityai repo is no longer on Hugging Face).
Checkpoint dir (env SSR_CKPT or argument): searched for '<...>/unet/config.json' and '<...>/vae/config.json'.
"""
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SD2 = "sd2-community/stable-diffusion-2"


def _find(root, sub):
    for d, dirs, files in sorted(os.walk(root)):
        if os.path.basename(d) == sub and "config.json" in files:
            return d
    raise FileNotFoundError(f"no {sub}/config.json under {root}")


class SSRB4:
    self_mask = True  # does not use the mask

    def __init__(self, ckpt=None, device="cuda", steps=20, seed=1234):
        os.environ.setdefault("HF_HOME", "/mnt/store/aarora24/mlsp_shadow/hf_home")
        os.environ.setdefault("TORCH_HOME", "/mnt/store/aarora24/mlsp_shadow/bench/ssr/torch_home")
        from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel

        ckpt = ckpt or os.environ["SSR_CKPT"]
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        dt = torch.float16
        unet = UNet2DConditionModel.from_pretrained(_find(ckpt, "unet"), torch_dtype=dt)
        vae = AutoencoderKL.from_pretrained(os.path.dirname(_find(ckpt, "vae")), subfolder="vae", torch_dtype=dt)
        self.add_cfw = bool(getattr(vae.config, "add_cfw", False))
        self.add_dino = bool(getattr(vae.config, "add_dino", False))
        self.dino = None
        if self.add_dino:
            self.dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14", trust_repo=True).to(dt).to(device)
        sched = DDPMScheduler.from_pretrained(SD2, subfolder="scheduler")
        sched.register_to_config(prediction_type="sample")
        self.pipe = StableDiffusionPipeline.from_pretrained(SD2, unet=unet, vae=vae, scheduler=sched, torch_dtype=dt,
                                                            safety_checker=None, requires_safety_checker=False)
        self.pipe.set_progress_bar_config(disable=True)
        self.pipe.to(device)
        self.device, self.dt, self.steps = device, dt, steps
        print(f"SSR: ckpt {ckpt} add_cfw {self.add_cfw} add_dino {self.add_dino}", flush=True)

    @torch.no_grad()
    def __call__(self, img, mask=None):
        """img (H, W, 3) float in [0, 1] -> (H, W, 3) float."""
        x = torch.from_numpy(np.round(img * 255).transpose(2, 0, 1)).float()
        h, w = x.shape[-2:]
        m = 16  # authors' padding rule (adds a full 16 when already a multiple; then pads 0)
        H, W = ((h + m) // m) * m, ((w + m) // m) * m
        ph, pw = (H - h if h % m else 0), (W - w if w % m else 0)
        x = F.pad(x[None], (0, pw, 0, ph), mode="reflect")[0]
        nh, nw = h + ph, w + pw
        x = (x / 255.0 * 2.0 - 1.0)[None]
        dino = None
        if self.add_dino:
            up = nn.UpsamplingBilinear2d(size=(int(nh * 14 / 16), int(nw * 14 / 16)))
            dino = self.dino.get_intermediate_layers(up(x).to(self.dt).to(self.device), 4, True)[3]
        out = self.pipe(x, "", dino=dino, add_cfw=self.add_cfw, num_inference_steps=self.steps, output_type="pil").images[0]
        return np.asarray(out.crop((0, 0, w, h))).astype(np.float64) / 255.0
