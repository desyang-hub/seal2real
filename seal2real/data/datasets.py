"""Datasets for Seal2Real.

Both sides of Seal-DB are unpaired:

  * ``RealDataset``  -- real seal images, **no annotations**
  * ``FakeDataset``  -- traditionally-synthesised seal images

Differences from the official repository: every directory is a constructor
argument (the official ``RealDataset`` silently ignored ``dir_train`` and used
a hardcoded placeholder path), RGBA inputs are composited on white instead of
being flattened to black, and augmentation is explicit and off by default
because the paper describes no augmentation.
"""
from __future__ import annotations

import os

import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def find_images(directory: str) -> list[str]:
    """Recursively list image files, sorted for reproducibility."""
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"dataset directory not found: {directory}")
    out: list[str] = []
    for root, _, files in os.walk(directory):
        for f in sorted(files):
            if f.lower().endswith(IMAGE_SUFFIXES):
                out.append(os.path.join(root, f))
    return out


def to_rgb(image: Image.Image) -> Image.Image:
    """RGB, compositing any alpha channel onto white."""
    if image.mode in ("RGBA", "LA", "P"):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")
    return image.convert("RGB")


def build_transform(size: int = 512, augment: bool = False):
    ops: list = []
    if augment:
        ops += [T.RandomResizedCrop(size, scale=(0.8, 1.0), ratio=(0.95, 1.05)),
                T.RandomRotation(5)]
    else:
        ops += [T.Resize((size, size))]
    ops += [T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)]
    return T.Compose(ops)


class _SealDatasetBase(Dataset):
    def __init__(self, dir_train: str, size: int = 512, transform=None,
                 augment: bool = False):
        self.dir_train = dir_train
        self.size = size
        self.transform = transform or build_transform(size, augment)
        everything = find_images(dir_train)
        # Seal-DB directories also hold mask_/rgba_ sidecars; when the naming
        # convention is present only the img_* samples are training samples.
        prefixed = [p for p in everything
                    if os.path.basename(p).startswith("img_")]
        self.image_paths = prefixed or everything
        if not self.image_paths:
            raise ValueError(f"No images found in {dir_train}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def _load(self, idx: int) -> torch.Tensor:
        return self.transform(to_rgb(Image.open(self.image_paths[idx])))


class RealDataset(_SealDatasetBase):
    """Unpaired real seal images (no ground-truth labels)."""

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self._load(idx)


class FakeDataset(_SealDatasetBase):
    """Traditionally-synthesised seal images.

    Returns ``(image, label)`` for backwards compatibility with the official
    repository.  ``label`` is 1 when the path contains ``real`` (used only by
    the authenticity task), otherwise 0; the generation pipeline itself is
    unpaired and ignores it.
    """

    def __init__(self, dir_train: str, **kwargs):
        super().__init__(dir_train, **kwargs)
        self.labels = [torch.tensor(1 if "real" in p.lower() else 0)
                       for p in self.image_paths]

    def __getitem__(self, idx: int):
        return self._load(idx), self.labels[idx]
