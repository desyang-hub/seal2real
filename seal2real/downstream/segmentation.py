"""Downstream task 1 -- seal segmentation (paper Table 2, U-Net, MIOU).

The paper trains a U-Net [36] on the generated data and reports MIOU on real
documents.  The model here returns **logits**; use
``torch.nn.functional.binary_cross_entropy_with_logits`` and :func:`miou`.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class SealSegmentationUNet(nn.Module):
    """Four-level U-Net, single-channel logit output."""

    def __init__(self, in_ch: int = 3, out_ch: int = 1, base: int = 32):
        super().__init__()
        c1, c2, c3, c4 = base, base * 2, base * 4, base * 8
        self.e0, self.e1, self.e2, self.e3 = (_block(in_ch, c1), _block(c1, c2),
                                              _block(c2, c3), _block(c3, c4))
        self.bottleneck = _block(c4, c4)
        self.u3 = nn.ConvTranspose2d(c4, c3, 2, stride=2)
        self.d3 = _block(c3 * 2, c3)
        self.u2 = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.d2 = _block(c2 * 2, c2)
        self.u1 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.d1 = _block(c1 * 2, c1)
        self.head = nn.Conv2d(c1, out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e0 = self.e0(x)
        e1 = self.e1(F.max_pool2d(e0, 2))
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        b = self.bottleneck(e3)
        d3 = self.d3(torch.cat([self.u3(b), e2], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e1], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e0], 1))
        return self.head(d1)          # logits


def miou(logits: torch.Tensor, target: torch.Tensor,
         threshold: float = 0.5) -> float:
    """Binary mean Intersection-over-Union; ``logits`` are pre-sigmoid."""
    pred = (torch.sigmoid(logits) > threshold).float()
    target = (target > 0.5).float()
    inter = (pred * target).sum()
    union = pred.sum() + target.sum() - inter
    if union.item() == 0:
        return 1.0
    return (inter / union).item()
