"""Downstream task 2 — Seal Authenticity Verification  (paper Table 2, CLIP).

Binary classification: real seal vs. fake (synthetic) seal.
Uses CLIP image features + a logistic-regression head.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class CLIPAuthenticityClassifier(nn.Module):
    """CLIP image encoder (frozen) + linear probe."""

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32"):
        super().__init__()
        from transformers import CLIPModel
        self.clip = CLIPModel.from_pretrained(model_name)
        for p in self.clip.parameters():
            p.requires_grad_(False)
        dim = self.clip.config.projection_dim  # 512 for ViT-B/32
        self.head = nn.Linear(dim, 1)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        feats = self.clip.get_image_features(pixel_values=pixel_values)
        feats = torch.nn.functional.normalize(feats, dim=-1)
        return self.head(feats).squeeze(-1)


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    pred = (logits > 0).long()
    return (pred == labels).float().mean().item()
