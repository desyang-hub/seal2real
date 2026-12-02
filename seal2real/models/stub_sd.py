"""CPU-only stand-in for the Stable Diffusion backend (`sd.stub: true`).

Purpose: let the *training loops* (Stage 1 and Stage 2) be smoke-tested and
unit-tested on a machine with no GPU, no `diffusers` install and no 5 GB of
model weights.  It implements exactly the same interface as
:class:`seal2real.models.sd_adapter.DiffusersBackend`:

    predict(image, embedding, t) -> (eps_hat, eps_target)
    encode_text(text)            -> [1, L, D]
    denoiser_parameters()        -> iterable of theta tensors
    set_denoiser_trainable(flag)
    sample(embedding, steps, size) -> image tensor in [-1, 1]
    denoiser_state_dict() / load_denoiser_state_dict(sd)

Numbers produced by this backend are meaningless; it exists only to exercise
control flow, gradient routing and checkpoint round-trips.
"""
from __future__ import annotations

import zlib

import torch
import torch.nn as nn


class StubBackend(nn.Module):
    """Tiny conv denoiser operating directly in pixel space."""

    is_stub = True

    def __init__(self, embed_dim: int = 32, max_length: int = 77,
                 cond_channels: int = 8):
        super().__init__()
        self.embed_dim = embed_dim
        self.max_length = max_length
        self.cond_channels = cond_channels

        # theta: everything Eq.2 / Eq.6 may update.  Both branches of Eq.6
        # (the fake prompt and the U-Net) live here so that
        # ``denoiser_state_dict()`` is a flat mapping, like the real backend.
        self.denoiser = nn.ModuleDict({
            "cond_proj": nn.Linear(embed_dim, cond_channels),
            "unet": nn.Sequential(
                nn.Conv2d(3 + cond_channels, 16, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, 16, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, 3, 3, padding=1),
            ),
        })

    # -- conditioning ------------------------------------------------------
    def encode_text(self, text: str) -> torch.Tensor:
        gen = torch.Generator().manual_seed(zlib.crc32(text.encode("utf-8")))
        return torch.randn(1, self.max_length, self.embed_dim, generator=gen) * 0.02

    def _cond_map(self, embedding: torch.Tensor, batch: int, size: int) -> torch.Tensor:
        emb = embedding.expand(batch, -1, -1) if embedding.shape[0] == 1 else embedding
        c = self.denoiser["cond_proj"](emb.mean(dim=1))
        return c.view(batch, self.cond_channels, 1, 1).expand(-1, -1, size, size)

    # -- core interface ----------------------------------------------------
    def predict(self, image: torch.Tensor, embedding: torch.Tensor,
                t: torch.Tensor):
        batch, _, h, w = image.shape
        noise = torch.randn_like(image)
        level = (t.to(image.dtype) / 1000.0).view(batch, 1, 1, 1)
        noisy = image * (1.0 - level) + noise * level
        eps_hat = self.denoiser["unet"](
            torch.cat([noisy, self._cond_map(embedding, batch, h)], 1))
        return eps_hat, noise

    @torch.no_grad()
    def sample(self, embedding: torch.Tensor, num_steps: int = 4,
               size: int = 64) -> torch.Tensor:
        x = torch.randn(1, 3, size, size, device=embedding.device)
        for i in range(num_steps):
            t = torch.full((1,), int(1000 * (1.0 - i / num_steps)),
                           dtype=torch.long, device=embedding.device)
            eps_hat, _ = self.predict(x, embedding, t)
            x = x - 0.3 * eps_hat
        return torch.tanh(x)

    # -- theta plumbing ----------------------------------------------------
    def denoiser_parameters(self):
        return self.denoiser.parameters()

    def set_denoiser_trainable(self, flag: bool) -> None:
        self.denoiser.requires_grad_(flag)
        self.denoiser.train(flag)

    def denoiser_state_dict(self):
        return self.denoiser.state_dict()

    def load_denoiser_state_dict(self, state) -> None:
        self.denoiser.load_state_dict(state)
