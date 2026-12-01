"""Downstream task 1 — Seal Segmentation  (paper Table 2, U-Net, MIOU)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SealSegmentationUNet(nn.Module):
    """Small U-Net for binary seal segmentation (background / seal)."""

    def __init__(self, in_ch: int = 3, out_ch: int = 1, base: int = 32):
        super().__init__()
        chs = [base, base * 2, base * 4, base * 8]

        def block(c_in, c_out):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, padding=1),
                nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
                nn.Conv2d(c_out, c_out, 3, padding=1),
                nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            )

        self.e0 = block(in_ch, chs[0])
        self.e1 = block(chs[0], chs[1])
        self.e2 = block(chs[1], chs[2])
        self.e3 = block(chs[2], chs[3])
        self.bot = block(chs[3], chs[3])

        self.u3 = nn.ConvTranspose2d(chs[3], chs[2], 2, stride=2)
        self.d3 = block(chs[2] * 2, chs[2])
        self.u2 = nn.ConvTranspose2d(chs[2], chs[1], 2, stride=2)
        self.d2 = block(chs[1] * 2, chs[1])
        self.u1 = nn.ConvTranspose2d(chs[1], chs[0], 2, stride=2)
        self.d1 = block(chs[0] * 2, chs[0])
        self.head = nn.Conv2d(chs[0], out_ch, 1)

    def forward(self, x):
        e0 = self.e0(x)
        e1 = self.e1(F.max_pool2d(e0, 2))
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        b = self.bot(e3)
        d3 = self.d3(torch.cat([self.u3(b), e2], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e1], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e0], 1))
        return torch.sigmoid(self.head(d1))


def miou(pred: torch.Tensor, target: torch.Tensor,
         threshold: float = 0.5) -> float:
    """Mean Intersection-over-Union for binary masks."""
    pred = (pred > threshold).float()
    target = (target > 0.5).float()
    inter = (pred * target).sum()
    union = pred.sum() + target.sum() - inter
    if union == 0:
        return 1.0
    return (inter / union).item()
