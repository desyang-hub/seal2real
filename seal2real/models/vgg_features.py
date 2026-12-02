"""Multi-layer VGG-19 feature extractor for Eq.4 (paper p.10).

The paper defines

    L_content = sum_{l=0}^{4} a_l || Phi^l(I_f) - Phi^l(I_s) ||_2

i.e. a weighted sum over **five** layers of a pre-trained VGG network.
The previous revision of this file extracted a single layer (index 32) and
used it for a made-up "L_image" term; that is gone.

Assumptions (the paper does not specify them -- see README "assumptions"):
  * "l from 0 to 4" is read as the five block-end ReLU activations of
    VGG-19, i.e. the outputs of ``features[3, 8, 17, 26, 35]``
    (relu1_2, relu2_2, relu3_4, relu4_4, relu5_2).
  * all ``a_l`` default to 1.0.
"""
from __future__ import annotations

from typing import List, Sequence

import torch
import torch.nn as nn
import torchvision.models as models

# block-end ReLUs of torchvision's vgg19.features
DEFAULT_LAYER_IDS = (3, 8, 17, 26, 35)


class VGGFeatureExtractor(nn.Module):
    """Returns the feature maps of several VGG-19 layers in one forward pass.

    Input is expected in ``[-1, 1]`` (the range used everywhere else in this
    project); it is mapped to ``[0, 1]`` and ImageNet-normalised internally.
    """

    def __init__(self, layer_ids: Sequence[int] = DEFAULT_LAYER_IDS,
                 pretrained: bool = True):
        super().__init__()
        ids = sorted(int(i) for i in layer_ids)
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate layer ids: {layer_ids}")
        if ids[0] < 0:
            raise ValueError(f"negative layer id: {layer_ids}")

        weights = models.VGG19_Weights.IMAGENET1K_V1 if pretrained else None
        vgg = models.vgg19(weights=weights)

        self.layer_ids: List[int] = ids
        self.features = nn.Sequential(*list(vgg.features.children())[: ids[-1] + 1])
        self.features.eval()
        for p in self.features.parameters():
            p.requires_grad_(False)

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    # -- preprocessing -----------------------------------------------------
    def _preprocess(self, x: torch.Tensor) -> torch.Tensor:
        x01 = (x + 1.0) / 2.0 if x.min() < 0 else x
        return (x01 - self.mean) / self.std

    # -- feature extraction ------------------------------------------------
    def forward_multi(self, x: torch.Tensor) -> List[torch.Tensor]:
        h = self._preprocess(x)
        wanted = set(self.layer_ids)
        out: List[torch.Tensor] = []
        for idx, layer in enumerate(self.features):
            h = layer(h)
            if idx in wanted:
                out.append(h)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Last requested layer only (convenience / visualisation)."""
        return self.forward_multi(x)[-1]


def vgg_feature_loss(forged: torch.Tensor, target: torch.Tensor,
                     extractor: VGGFeatureExtractor,
                     layer_weights: Sequence[float] | None = None) -> torch.Tensor:
    """Eq.4 convenience wrapper (delegates to :func:`seal2real.losses.eq4_content_loss`)."""
    from . import losses as _losses

    if layer_weights is None:
        layer_weights = [1.0] * len(extractor.layer_ids)
    return _losses.eq4_content_loss(extractor.forward_multi, forged, target,
                                    layer_weights)
