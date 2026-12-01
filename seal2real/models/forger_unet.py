"""Forger U-Net  f_phi  (paper Fig. 4a).

A simple U-Net that maps a traditionally-synthesized seal image I_s
to a forged (realistic-looking) seal image I_f = f_phi(I_s).

Architecture: 4-level U-Net with residual blocks and channel multiplies
[1, 2, 4, 8] over `base_channels`.  Input / output are 3-channel images
in [-1, 1].
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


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
    """U-Net for the forger network (Eq. 3-6)."""

    def __init__(self, in_ch: int = 3, out_ch: int = 3, base_channels: int = 32,
                 depths: int = 4):
        super().__init__()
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

        d3 = self.up3(b)
        d3 = self.dec3(torch.cat([d3, e2], dim=1))
        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e1], dim=1))
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e0], dim=1))

        return torch.tanh(self.head(d1))  # output in [-1, 1]
