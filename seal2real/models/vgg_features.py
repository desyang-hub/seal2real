"""VGG-19 feature extractor for the L_image term (paper Eq. 6).

Extracts multi-scale feature maps from a pre-trained VGG-19 and computes
the L2 distance between the forged image and the synthetic input at a
chosen layer, encouraging semantic / texture similarity.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as models


class VGGFeatureExtractor(nn.Module):
    """Forward an image through VGG-19 up to `layer_idx` and return the
    intermediate feature map.

    layer_idx is the index into the `features` Sequential.
    A useful default is 32 (block4_3), which captures mid-level texture.
    """

    def __init__(self, layer_idx: int = 32):
        super().__init__()
        vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1)
        self.features = nn.Sequential(*list(vgg.features.children())[:layer_idx + 1])
        self.features.eval()
        for p in self.features.parameters():
            p.requires_grad_(False)
        # ImageNet normalisation constants
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @torch.no_grad()
    def _preprocess(self, x: torch.Tensor) -> torch.Tensor:
        # expects x in [0, 1]
        return (x - self.mean.to(x)) / self.std.to(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, 3, H, W] in [0, 1].  Returns the feature map at layer_idx."""
        return self.features(self._preprocess(x))


def vgg_feature_loss(forged: torch.Tensor, target: torch.Tensor,
                     extractor: VGGFeatureExtractor) -> torch.Tensor:
    """L_image  (Eq. 6):  L2 distance between VGG feature maps."""
    feat_f = extractor(forged.clamp(0, 1))
    feat_t = extractor(target.clamp(0, 1))
    return torch.nn.functional.mse_loss(feat_f, feat_t)
