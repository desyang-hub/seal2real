"""Downstream task 3 — Text Recognition under Seal  (paper Table 2).

The paper uses SwinTextSpotter, which is heavy.  This module provides a
lighter CNN-based OCR baseline that can be swapped for SwinTextSpotter
if the user has the weights.

The task: given a document image with a seal overlaid, recognise the
text *under* the seal (i.e. the document text that the seal partially
covers).  In practice we train on the synthetic set where the ground-
truth text is known from the synthesis metadata.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class SimpleOCR(nn.Module):
    """Small CNN classifier over a fixed character set.

    For a full OCR pipeline, replace with SwinTextSpotter or PaddleOCR.
    This class is a placeholder that trains a 1-D character classifier
    on the seal-text labels from the synthesis metadata.
    """

    def __init__(self, num_classes: int = 100, hidden: int = 256):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, hidden), nn.ReLU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.cnn(x))


def ocr_accuracy(pred: torch.Tensor, target: torch.Tensor) -> float:
    return (pred.argmax(-1) == target).float().mean().item()
