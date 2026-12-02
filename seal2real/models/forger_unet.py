"""Forger U-Net  f_phi  (paper Fig. 4a).

Maps a traditionally synthesised seal image ``I_s`` to a forged, realistic
image ``I_f = f_phi(I_s)`` with the same geometry (circle, star, text), so the
annotations of ``I_s`` remain valid -- that is what lets Seal-DB be labelled
automatically.

Fixed 4-level encoder/decoder; ``base_channels`` and ``depths`` are stored on
the instance and inside checkpoints so that inference can rebuild the exact
architecture that was trained.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

FORMAT_VERSION = 2


def _conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class ForgerUNet(nn.Module):
    """U-Net for the forger network (Eq.3 - Eq.6)."""

    def __init__(self, in_ch: int = 3, out_ch: int = 3, base_channels: int = 32,
                 depths: int = 4):
        super().__init__()
        if depths != 4:
            raise ValueError(
                "ForgerUNet has a fixed 4-level encoder/decoder; "
                f"depths must be 4, got {depths}")
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.base_channels = base_channels
        self.depths = depths

        chs = [base_channels * (2 ** i) for i in range(depths)]

        self.enc0 = _conv_block(in_ch, chs[0])
        self.enc1 = _conv_block(chs[0], chs[1])
        self.enc2 = _conv_block(chs[1], chs[2])
        self.enc3 = _conv_block(chs[2], chs[3])

        self.bottleneck = _conv_block(chs[3], chs[3])

        self.up3 = nn.ConvTranspose2d(chs[3], chs[2], 2, stride=2)
        self.dec3 = _conv_block(chs[2] * 2, chs[2])
        self.up2 = nn.ConvTranspose2d(chs[2], chs[1], 2, stride=2)
        self.dec2 = _conv_block(chs[1] * 2, chs[1])
        self.up1 = nn.ConvTranspose2d(chs[1], chs[0], 2, stride=2)
        self.dec1 = _conv_block(chs[0] * 2, chs[0])

        self.head = nn.Conv2d(chs[0], out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e0 = self.enc0(x)
        e1 = self.enc1(F.max_pool2d(e0, 2))
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))

        b = self.bottleneck(e3)

        d3 = self.dec3(torch.cat([self.up3(b), e2], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e1], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e0], dim=1))
        return torch.tanh(self.head(d1))       # [-1, 1]

    # -- checkpointing -----------------------------------------------------
    def arch(self) -> dict:
        return {"in_ch": self.in_ch, "out_ch": self.out_ch,
                "base_channels": self.base_channels, "depths": self.depths}


def save_forger(model: ForgerUNet, path: str) -> None:
    """Save weights together with the architecture needed to rebuild them."""
    torch.save({"format": FORMAT_VERSION, "arch": model.arch(),
                "state_dict": model.state_dict()}, path)


def load_forger(path: str, device: torch.device | str = "cpu",
                fallback_arch: dict | None = None) -> ForgerUNet:
    """Rebuild a forger from a checkpoint.

    Accepts both the current ``{"arch", "state_dict"}`` format and a bare
    ``state_dict`` (legacy checkpoints, architecture taken from
    ``fallback_arch``).
    """
    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, dict) and obj.get("format") == FORMAT_VERSION:
        model = ForgerUNet(**obj["arch"])
        model.load_state_dict(obj["state_dict"])
    else:
        if fallback_arch is None:
            raise ValueError(
                f"{path} is a legacy bare state_dict; pass fallback_arch so the "
                "architecture can be reconstructed")
        model = ForgerUNet(**fallback_arch)
        model.load_state_dict(obj)
    return model.to(torch.device(device)).eval()
