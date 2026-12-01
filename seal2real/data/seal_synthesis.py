"""Traditional seal synthesis — generates the "fake" side of Seal-DB.

Paper Sec. 1 describes a geometric/template-based method: a red circle,
a five-pointed star, and organization-name text arranged in an arc.
This module reproduces that pipeline with PIL + OpenCV so the user can
build a synthetic dataset without any real seal samples.

Output per sample:
    <out_dir>/img_<id>.jpg       document image with the seal composited
    <out_dir>/mask_<id>.png      binary seal mask (for segmentation)
    <out_dir>/meta_<id>.txt      seal text + geometry (for OCR / authenticity)
"""
from __future__ import annotations

import math
import os
import random
import textwrap
from typing import List, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _five_point_star(cx: float, cy: float, outer_r: float, inner_r: float,
                     points: int = 5, rotation_deg: float = -90.0) -> np.ndarray:
    """Return a binary star mask of shape (H, W) centered at (cx, cy).

    cx, cy are the centre *within the output array* (usually outer_r).
    """
    H = W = int(2 * outer_r) + 4
    mask = np.zeros((H, W), dtype=np.uint8)
    angles = []
    for i in range(points * 2):
        r = outer_r if i % 2 == 0 else inner_r
        a = math.radians(rotation_deg + i * 180.0 / points)
        angles.append((int(cx + r * math.cos(a)), int(cy + r * math.sin(a))))
    pts = np.array(angles, dtype=np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(mask, [pts], 255)
    return mask


def _arc_text(draw: ImageDraw.ImageDraw, center: tuple, radius: float,
              text: str, font: ImageFont.FreeTypeFont, start_angle: float = -90.0):
    """Draw text along an arc (top half of circle).  Angles in degrees."""
    cx, cy = center
    n = len(text)
    if n == 0:
        return
    total_span = min(180.0, n * 12.0)  # ~12 deg per char max
    for i, ch in enumerate(text):
        a = math.radians(start_angle - total_span / 2 + total_span * i / max(n - 1, 1))
        x = cx + radius * math.cos(a)
        y = cy + radius * math.sin(a)
        draw.text((x, y), ch, font=font, anchor="mm")


# ---------------------------------------------------------------------------
# main synthesis
# ---------------------------------------------------------------------------

def synthesize_seal(
    doc: Image.Image,
    seal_text: str,
    cx: int, cy: int,
    radius: int = 120,
    star_outer: float = 0.45,
    color: tuple = (220, 30, 30),
    opacity: float = 0.85,
    font_size: int = 18,
    font_path: Optional[str] = None,
) -> tuple[Image.Image, np.ndarray]:
    """Composite a traditional Chinese-style seal onto a document.

    Returns (composited_image, binary_mask).
    """
    W, H = doc.size
    cx = max(radius + 5, min(W - radius - 5, cx))
    cy = max(radius + 5, min(H - radius - 5, cy))

    seal_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(seal_layer)

    # outer circle (two strokes for thickness)
    for r, w in [(radius, 4), (radius - 6, 2)]:
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=color, width=w)

    # five-pointed star in the centre
    outer_r = radius * star_outer
    inner_r = outer_r * 0.4
    star = _five_point_star(outer_r, outer_r, outer_r, inner_r)
    # paste star onto seal_layer at the correct offset
    sh, sw = star.shape
    sx = int(cx - outer_r) - 2
    sy = int(cy - outer_r) - 2
    star_rgba = np.zeros((sh, sw, 4), dtype=np.uint8)
    star_rgba[star > 0] = (*color, 255)
    star_img = Image.fromarray(star_rgba, "RGBA")
    px, py = max(0, sx), max(0, sy)
    # crop star to fit within seal_layer bounds
    cw = min(sw, W - px)
    ch_ = min(sh, H - py)
    star_crop = star_img.crop((0, 0, cw, ch_))
    seal_layer.paste(star_crop, (px, py), star_crop)

    # arc text (top)
    if font_path and os.path.isfile(font_path):
        font = ImageFont.truetype(font_path, font_size)
    else:
        font = ImageFont.load_default()
    _arc_text(draw, (cx, cy), radius * 0.78, seal_text, font, start_angle=-90.0)

    # apply opacity
    alpha = seal_layer.split()[3].point(lambda v: int(v * opacity))
    seal_layer.putalpha(alpha)

    composited = Image.alpha_composite(doc.convert("RGBA"), seal_layer).convert("RGB")

    # binary mask
    mask_arr = np.zeros((H, W), dtype=np.uint8)
    alpha_arr = np.array(seal_layer.split()[3])
    mask_arr[alpha_arr > 0] = 255

    return composited, mask_arr


def _random_seal_text() -> str:
    orgs = [
        "深圳市科技创新委员会", "中国科学院深圳先进技术研究院",
        "华为技术有限公司", "腾讯科技（深圳）有限公司",
        "北京大学", "清华大学", "上海交通大学",
        "深圳市市场监督管理局", "国家税务总局深圳市税务局",
        "深圳市人民政府", "广东省高级人民法院",
    ]
    return random.choice(orgs)


def generate_seal_db(
    doc_dir: str,
    out_dir: str,
    num_samples: int = 20000,
    font_path: Optional[str] = None,
    seed: int = 42,
) -> None:
    """Generate a Seal-DB-style synthetic dataset.

    Args:
        doc_dir:   directory of seal-free document images (jpg/png).
        out_dir:   where to write composited images + masks + meta.
        num_samples: how many samples to create (reuses docs cyclically).
        font_path: optional TTF for Chinese text (e.g. simsun.ttc).
        seed:      RNG seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.makedirs(out_dir, exist_ok=True)

    docs: list[str] = []
    for root, _, files in os.walk(doc_dir):
        for f in sorted(files):
            if f.lower().endswith((".png", ".jpg", ".jpeg")):
                docs.append(os.path.join(root, f))
    if not docs:
        raise ValueError(f"No document images found in {doc_dir}")

    print(f"[seal_synthesis] {len(docs)} docs -> {num_samples} samples in {out_dir}")

    for i in range(num_samples):
        doc_path = docs[i % len(docs)]
        doc = Image.open(doc_path).convert("RGB")
        W, H = doc.size

        # random seal placement
        margin = 100
        cx = random.randint(margin, W - margin)
        cy = random.randint(margin, H - margin)
        radius = random.randint(80, min(160, min(W, H) // 3))
        text = _random_seal_text()

        img, mask = synthesize_seal(doc, text, cx, cy, radius=radius, font_path=font_path)

        img.save(os.path.join(out_dir, f"img_{i:06d}.jpg"), quality=95)
        Image.fromarray(mask).save(os.path.join(out_dir, f"mask_{i:06d}.png"))
        with open(os.path.join(out_dir, f"meta_{i:06d}.txt"), "w", encoding="utf-8") as fh:
            fh.write(f"text={text}\ncx={cx}\ncy={cy}\nradius={radius}\n")

        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{num_samples}")

    print("[seal_synthesis] done.")
