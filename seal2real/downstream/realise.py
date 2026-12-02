"""Turn a traditional synthetic dataset into a Seal2Real "realised" one.

Paper Table 2 compares two training sets of the *same size*:

    (A) "Traditional Synthetic Seal Dataset"
    (B) "Our Realisation Dataset"   -- (A) passed through f_phi

Because f_phi is geometry-preserving, the mask / text annotations of (A) stay
valid for (B); they are copied alongside so the downstream loaders can pair
images with labels in both arms.
"""
from __future__ import annotations

import os
import shutil
from typing import Iterable

import torch
from PIL import Image
from tqdm import tqdm
import torchvision.transforms as T

from ..data.datasets import to_rgb
from ..models.forger_unet import load_forger

SIDECAR_PREFIXES = ("mask_", "meta_", "rgba_")


class DatasetRealiser:
    def __init__(self, cfg: dict, device: torch.device,
                 forger_ckpt: str | None = None):
        self.cfg = cfg
        self.device = device
        self.resolution = int(cfg["sd"].get("resolution", 512))
        s2 = cfg["stage2"]

        ckpt = forger_ckpt or os.path.join(cfg["data"]["out_dir"],
                                           "stage2", "forger_final.pth")
        if not os.path.isfile(ckpt):
            raise FileNotFoundError(
                f"forger checkpoint not found: {ckpt}; run Stage 2 first")
        try:
            self.forger = load_forger(ckpt, device)
        except ValueError:
            self.forger = load_forger(
                ckpt, device,
                fallback_arch={"base_channels": int(s2["unet_base_channels"]),
                               "depths": int(s2["unet_depths"])})

        self.transform = T.Compose([T.Resize((self.resolution, self.resolution)),
                                    T.ToTensor(),
                                    T.Normalize([0.5] * 3, [0.5] * 3)])

    @torch.no_grad()
    def forge_image(self, image: Image.Image) -> Image.Image:
        x = self.transform(to_rgb(image)).unsqueeze(0).to(self.device)
        out = (self.forger(x) + 1) / 2
        return Image.fromarray(
            (out[0].permute(1, 2, 0).cpu().numpy() * 255).astype("uint8"))

    def realise_dir(self, src_dir: str, dst_dir: str,
                    limit: int | None = None,
                    overwrite: bool = False) -> int:
        """Forge every ``img_*`` in ``src_dir`` into ``dst_dir``; returns count."""
        if not os.path.isdir(src_dir):
            raise FileNotFoundError(f"source dataset not found: {src_dir}")
        os.makedirs(dst_dir, exist_ok=True)

        names: Iterable[str] = sorted(
            f for f in os.listdir(src_dir)
            if f.startswith("img_") and f.lower().endswith((".jpg", ".png", ".jpeg")))
        names = list(names)
        if limit is not None:
            names = names[:limit]

        done = 0
        for name in tqdm(names, desc="realise", leave=False):
            dst = os.path.join(dst_dir, name)
            if os.path.isfile(dst) and not overwrite:
                done += 1
                continue
            self.forge_image(Image.open(os.path.join(src_dir, name))).save(dst)
            stem = os.path.splitext(name)[0]
            for prefix in SIDECAR_PREFIXES:
                for ext in (".png", ".txt"):
                    src_side = os.path.join(src_dir, f"{prefix}{stem[4:]}{ext}")
                    if os.path.isfile(src_side):
                        shutil.copy2(src_side,
                                     os.path.join(dst_dir, os.path.basename(src_side)))
            done += 1
        return done
