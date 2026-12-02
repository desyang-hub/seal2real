"""Stable Diffusion backend adapter.

Wraps the diffusers pipeline behind the small interface that
:mod:`seal2real.losses` and the two training loops need, so that:

  * Stage 1 can freeze/unfreeze theta explicitly (Eq.1 vs Eq.2),
  * Stage 2 can hand theta **and** the fake prompt to the optimiser (Eq.6),
  * a CPU stub can replace the whole thing for tests (``sd.stub``).

Interface (shared with :class:`seal2real.models.stub_sd.StubBackend`):

    predict(image, embedding, t) -> (eps_hat, eps_target)
    encode_text(text)            -> [1, L, D]
    denoiser_parameters()
    set_denoiser_trainable(bool)
    sample(embedding, steps, size) -> image tensor in [-1, 1]
    denoiser_state_dict() / load_denoiser_state_dict(sd)
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .stub_sd import StubBackend

# SD 2.x / 1.x latent scaling factor, as used by the official repo
LATENT_SCALE = 0.18215


class DiffusersBackend(nn.Module):
    """Real backend.  Imports `diffusers` lazily so the rest of the package
    stays importable on a machine without it."""

    is_stub = False

    def __init__(self, model_id: str, local_path: str | None = None,
                 device: torch.device | str = "cpu", precision: str = "fp16"):
        super().__init__()
        from diffusers import DDIMScheduler, StableDiffusionPipeline

        self.device = torch.device(device)
        self.dtype = (torch.float16
                      if precision == "fp16" and self.device.type == "cuda"
                      else torch.float32)

        source = local_path or model_id
        self.pipe = StableDiffusionPipeline.from_pretrained(
            source,
            safety_checker=None,
            torch_dtype=self.dtype,
            scheduler=DDIMScheduler(
                beta_start=0.00085, beta_end=0.012,
                beta_schedule="scaled_linear",
                clip_sample=False, set_alpha_to_one=False,
            ),
        ).to(self.device)

        # VAE and CLIP text encoder are frozen for the whole project
        # (paper Sec 2.4: "the CLIP text encoder is kept frozen").
        for module in (self.pipe.vae, self.pipe.text_encoder):
            module.requires_grad_(False)
            module.eval()
        self.pipe.unet.eval()

        self.embed_dim = int(self.pipe.text_encoder.config.hidden_size) \
            if hasattr(self.pipe.text_encoder.config, "hidden_size") else None
        self.max_length = int(self.pipe.tokenizer.model_max_length)

    # -- text --------------------------------------------------------------
    def encode_text(self, text: str) -> torch.Tensor:
        ids = self.pipe.tokenizer(
            text, padding="max_length", max_length=self.max_length,
            truncation=True, return_tensors="pt",
        ).input_ids.to(self.device)
        with torch.no_grad():
            emb = self.pipe.text_encoder(ids)[0]
        if self.embed_dim is None:
            self.embed_dim = int(emb.shape[-1])
        return emb.detach()

    # -- core interface ----------------------------------------------------
    def predict(self, image: torch.Tensor, embedding: torch.Tensor,
                t: torch.Tensor):
        image = image.to(dtype=self.dtype)
        emb = embedding.to(dtype=self.dtype)
        z = self.pipe.vae.encode(image).latent_dist.sample() * LATENT_SCALE
        batch = z.shape[0]
        if emb.shape[0] == 1 and batch > 1:
            emb = emb.expand(batch, -1, -1)
        noise = torch.randn_like(z)
        noisy = self.pipe.scheduler.add_noise(z, noise, t)
        eps_hat = self.pipe.unet(noisy, t, encoder_hidden_states=emb).sample
        return eps_hat, noise

    @torch.no_grad()
    def sample(self, embedding: torch.Tensor, num_steps: int = 50,
               size: int = 512, guidance_scale: float = 7.5) -> torch.Tensor:
        """DDIM + classifier-free guidance; returns images in [-1, 1]."""
        emb = embedding.to(dtype=self.dtype)
        self.pipe.scheduler.set_timesteps(num_steps)
        shape = (emb.shape[0], self.pipe.unet.config.in_channels,
                 size // 8, size // 8)
        latents = torch.randn(shape, device=self.device, dtype=self.dtype) \
            * self.pipe.scheduler.init_noise_sigma

        uncond = self.encode_text("").to(dtype=self.dtype)
        for t in self.pipe.scheduler.timesteps:
            inp = self.pipe.scheduler.scale_model_input(
                torch.cat([latents, latents]), t)
            cond = torch.cat([uncond, emb])
            eps = self.pipe.unet(inp, t, encoder_hidden_states=cond).sample
            eps_u, eps_c = eps.chunk(2)
            eps = eps_u + guidance_scale * (eps_c - eps_u)
            latents = self.pipe.scheduler.step(eps, t, latents).prev_sample

        images = self.pipe.vae.decode(latents / LATENT_SCALE).sample
        return (images / 2 + 0.5).clamp(0, 1) * 2 - 1

    # -- theta plumbing ----------------------------------------------------
    def denoiser_parameters(self):
        return self.pipe.unet.parameters()

    def set_denoiser_trainable(self, flag: bool) -> None:
        self.pipe.unet.requires_grad_(flag)
        self.pipe.unet.train(flag)

    def denoiser_state_dict(self):
        return self.pipe.unet.state_dict()

    def load_denoiser_state_dict(self, state) -> None:
        self.pipe.unet.load_state_dict(state)


def build_backend(cfg: dict, device: torch.device):
    """Create the backend selected by ``cfg['sd']``."""
    sd_cfg = cfg["sd"]
    if sd_cfg.get("stub", False):
        return StubBackend()
    return DiffusersBackend(
        model_id=sd_cfg["model_id"],
        local_path=sd_cfg.get("local_path"),
        device=device,
        precision=sd_cfg.get("precision", "fp16"),
    )
