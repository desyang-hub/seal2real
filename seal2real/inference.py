"""Inference: generate seals with the learned priors, or realise a synthetic one.

Three entry points:

  * :meth:`Seal2RealInference.generate` -- the Stage-1 model conditioned on the
    learned real / fake prompt (paper Fig.7).
  * :meth:`Seal2RealInference.forge`    -- run the Stage-2 forger network on a
    traditionally synthesised seal, preserving geometry (paper Fig.8).
"""
from __future__ import annotations

import os

import torch
from PIL import Image
import torchvision.transforms as T

from .data.datasets import to_rgb
from .models.forger_unet import ForgerUNet, load_forger
from .models.sd_adapter import build_backend


class Seal2RealInference:
    def __init__(self, cfg: dict, device: torch.device,
                 stage1_ckpt: str | None = None,
                 stage2_ckpt: str | None = None,
                 backend=None):
        self.cfg = cfg
        self.device = device
        self.resolution = int(cfg["sd"].get("resolution", 512))

        self.backend = backend if backend is not None else build_backend(cfg, device)
        if getattr(self.backend, "is_stub", False):
            self.backend.to(device)
        self.backend.set_denoiser_trainable(False)

        stage1_ckpt = stage1_ckpt or os.path.join(cfg["data"]["out_dir"],
                                                  "stage1", "final.pth")
        if not os.path.isfile(stage1_ckpt):
            raise FileNotFoundError(f"Stage-1 checkpoint not found: {stage1_ckpt}")
        ckpt = torch.load(stage1_ckpt, map_location="cpu")
        self.backend.load_denoiser_state_dict(ckpt["denoiser"])
        self.real_embedding = ckpt["real_embedding"].to(device)
        self.fake_embedding = ckpt["fake_embedding"].to(device)

        self.forger: ForgerUNet | None = None
        stage2_ckpt = stage2_ckpt or os.path.join(cfg["data"]["out_dir"],
                                                  "stage2", "forger_final.pth")
        if os.path.isfile(stage2_ckpt):
            try:
                self.forger = load_forger(stage2_ckpt, device)
            except ValueError:
                # legacy checkpoint: fall back to the configured architecture
                s2 = cfg["stage2"]
                self.forger = load_forger(
                    stage2_ckpt, device,
                    fallback_arch={"base_channels": int(s2["unet_base_channels"]),
                                   "depths": int(s2["unet_depths"])})

    # ------------------------------------------------------------------
    @torch.no_grad()
    def generate(self, use_real: bool = True, num_steps: int = 50,
                 size: int | None = None) -> list[Image.Image]:
        """Unconditional-ish sampling from the learned prompt (paper Fig.7)."""
        emb = self.real_embedding if use_real else self.fake_embedding
        images = self.backend.sample(emb, num_steps=num_steps,
                                     size=size or self.resolution)
        images = (images.clamp(-1, 1) + 1) / 2
        return [Image.fromarray((img.permute(1, 2, 0).cpu().numpy() * 255)
                                .astype("uint8")) for img in images]

    # ------------------------------------------------------------------
    @torch.no_grad()
    def forge(self, synth_image: Image.Image) -> Image.Image:
        """f_phi(I_s): realistic seal with the geometry of the input preserved."""
        if self.forger is None:
            raise RuntimeError(
                "Forger weights not loaded; run Stage 2 or pass stage2_ckpt.")
        tf = T.Compose([T.Resize((self.resolution, self.resolution)),
                        T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])
        x = tf(to_rgb(synth_image)).unsqueeze(0).to(self.device)
        out = (self.forger(x) + 1) / 2
        return Image.fromarray((out[0].permute(1, 2, 0).cpu().numpy() * 255)
                               .astype("uint8"))
