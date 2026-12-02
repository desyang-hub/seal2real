"""Downstream task 2 -- seal authenticity verification (paper Table 2, CLIP).

A frozen CLIP image encoder with a linear probe, classifying real vs. fake
seals.  The paper describes this as "a CLIP-based approach [45]"; the exact
head is unspecified, so a linear probe is used (documented in README).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CLIPAuthenticityClassifier(nn.Module):
    """Frozen CLIP vision tower + linear head (logit)."""

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32"):
        super().__init__()
        from transformers import CLIPModel

        self.clip = CLIPModel.from_pretrained(model_name)
        for p in self.clip.parameters():
            p.requires_grad_(False)
        self.clip.eval()
        self.head = nn.Linear(int(self.clip.config.projection_dim), 1)

    def train(self, mode: bool = True):  # never unfreeze the backbone
        super().train(mode)
        self.clip.eval()
        return self

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            feats = self.clip.get_image_features(pixel_values=pixel_values)
        feats = F.normalize(feats, dim=-1)
        return self.head(feats).squeeze(-1)


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Binary accuracy with logit > 0 => class 1."""
    return ((logits > 0).long() == labels.long()).float().mean().item()
