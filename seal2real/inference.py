"""Inference — generate realistic seal images using the learned prompt priors.

After Stage 1 (and optionally Stage 2), you can:
  1. Generate a "real-looking" seal document image from the real prompt.
  2. Generate a "fake" seal document image from the fake prompt.
  3. Run the forger network on a synthetic seal to produce a realistic one.
"""
from __future__ import annotations

import os
import torch
from PIL import Image
from diffusers import DDIMScheduler
from diffusers.pipelines.stable_diffusion import StableDiffusionPipeline

from .models.forger_unet import ForgerUNet


class Seal2RealInference:
    def __init__(self, cfg: dict, device: torch.device,
                 stage1_ckpt: str | None = None,
                 stage2_ckpt: str | None = None):
        self.device = device
        sd_cfg = cfg["sd"]

        self.pipe = StableDiffusionPipeline.from_pretrained(
            sd_cfg["model_id"], safety_checker=None,
            scheduler=DDIMScheduler(beta_start=0.00085, beta_end=0.012,
                                    beta_schedule="scaled_linear",
                                    clip_sample=False, set_alpha_to_one=False),
        ).to(device)
        self.pipe.vae.eval()
        self.pipe.text_encoder.eval()
        self.pipe.unet.eval()

        # load stage-1 weights if available
        if stage1_ckpt and os.path.isfile(stage1_ckpt):
            ckpt = torch.load(stage1_ckpt, map_location="cpu")
            self.real_embedding = ckpt["real_embedding"].to(device)
            self.fake_embedding = ckpt["fake_embedding"].to(device)
            self.pipe.unet.load_state_dict(ckpt["unet"])
        else:
            raise FileNotFoundError(f"Stage-1 checkpoint not found: {stage1_ckpt}")

        # optional forger
        self.forger: ForgerUNet | None = None
        if stage2_ckpt and os.path.isfile(stage2_ckpt):
            s2 = cfg["stage2"]
            self.forger = ForgerUNet(
                base_channels=s2["unet_base_channels"],
                depths=s2["unet_depths"]).to(device)
            self.forger.load_state_dict(torch.load(stage2_ckpt, map_location="cpu"))
            self.forger.eval()

    # ------------------------------------------------------------------
    @torch.no_grad()
    def generate(self, use_real: bool = True, num_steps: int = 50,
                 height: int = 512, width: int = 512,
                 guidance_scale: float = 7.5,
                 generator: torch.Generator | None = None) -> list[Image.Image]:
        """Text-to-image generation conditioned on the learned prompt."""
        emb = self.real_embedding if use_real else self.fake_embedding
        self.pipe.scheduler.set_timesteps(num_steps)

        bs = emb.shape[0]
        shape = (bs, self.pipe.unet.in_channels, height // 8, width // 8)
        latents = torch.randn(shape, device=self.device,
                              dtype=emb.dtype) * self.pipe.scheduler.init_noise_sigma

        # classifier-free guidance with empty prompt
        uncond_ids = self.pipe.tokenizer(
            [""] * bs, padding="max_length",
            max_length=self.pipe.tokenizer.model_max_length,
            truncation=True, return_tensors="pt").input_ids.to(self.device)
        with torch.no_grad():
            uncond_emb = self.pipe.text_encoder(uncond_ids)[0]

        for t in self.pipe.scheduler.timesteps:
            inp = self.pipe.scheduler.scale_model_input(
                torch.cat([latents, latents]), t)
            cond = torch.cat([uncond_emb, emb.repeat(bs, 1, 1)])
            pred = self.pipe.unet(inp, t, encoder_hidden_states=cond).sample
            pred_uncond, pred_cond = pred.chunk(2)
            pred = pred_uncond + guidance_scale * (pred_cond - pred_uncond)
            latents = self.pipe.scheduler.step(pred, t, latents).prev_sample

        latents = latents / 0.18215
        images = self.pipe.vae.decode(latents).sample
        images = (images / 2 + 0.5).clamp(0, 1)
        return [Image.fromarray((img.cpu().permute(1, 2, 0).numpy() * 255).astype("uint8"))
                for img in images]

    # ------------------------------------------------------------------
    @torch.no_grad()
    def forge(self, synth_image: Image.Image) -> Image.Image:
        """Run the forger network on a synthetic seal document image."""
        if self.forger is None:
            raise RuntimeError("Forger not loaded. Pass stage2_ckpt.")
        import torchvision.transforms as T
        tf = T.Compose([
            T.Resize((512, 512)), T.ToTensor(),
            T.Normalize([0.5] * 3, [0.5] * 3),
        ])
        x = tf(synth_image.convert("RGB")).unsqueeze(0).to(self.device)
        out = self.forger(x)
        out = (out / 2 + 0.5).clamp(0, 1)
        return Image.fromarray(
            (out[0].cpu().permute(1, 2, 0).numpy() * 255).astype("uint8"))
