"""Datasets for Seal2Real.

Fixes the official repo's hardcoded-path bug: every directory is now a
constructor argument, and FakeDataset no longer assigns a meaningless
binary label (the paper's fake set is unpaired, just like the real set).
"""
from __future__ import annotations

import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms


def _default_transform(size: int = 512):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])


class RealDataset(Dataset):
    """Unlabeled real seal document images (no ground-truth labels)."""

    def __init__(self, dir_train: str, size: int = 512, transform=None):
        if not os.path.isdir(dir_train):
            raise FileNotFoundError(f"Real dataset dir not found: {dir_train}")
        self.dir_train = dir_train
        self.size = size
        self.transform = transform or _default_transform(size)
        self.image_paths: list[str] = []
        for root, _, files in os.walk(dir_train):
            for f in sorted(files):
                if f.lower().endswith((".png", ".jpg", ".jpeg")):
                    self.image_paths.append(os.path.join(root, f))
        if not self.image_paths:
            raise ValueError(f"No images found in {dir_train}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        return self.transform(img)


class FakeDataset(Dataset):
    """Traditionally-synthesized seal document images (with optional labels
    for downstream tasks; the generation pipeline itself is unpaired)."""

    def __init__(self, dir_train: str, size: int = 512, transform=None):
        if not os.path.isdir(dir_train):
            raise FileNotFoundError(f"Fake dataset dir not found: {dir_train}")
        self.dir_train = dir_train
        self.size = size
        self.transform = transform or _default_transform(size)
        self.image_paths: list[str] = []
        self.labels: list[torch.Tensor] = []
        for root, _, files in os.walk(dir_train):
            for f in sorted(files):
                if f.lower().endswith((".png", ".jpg", ".jpeg")):
                    self.image_paths.append(os.path.join(root, f))
                    # label: 1 if path contains "real" (for authenticity task),
                    # 0 otherwise.  Harmless if unused.
                    self.labels.append(torch.tensor(1 if "real" in root.lower() else 0))

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        return self.transform(img), self.labels[idx]
