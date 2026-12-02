"""Traditional seal synthesis -- the "fake" side of Seal-DB.

Paper Sec. 1 / Sec. 2.1: a geometric template (outer circle, five-pointed
star, organisation name along an arc), rendered with Pillow/OpenCV, and
"the generated seal is saved with a transparent background, allowing it to
be seamlessly overlaid onto the document image".

Two output modes:

``crop`` (default)
    The seal alone, rendered onto a square canvas -- this matches datasets
    whose samples are already seal-region crops.
``on_document``
    The seal composited onto a seal-free document page.

Files written per sample (``XXXXXX`` = 6-digit index)::

    img_XXXXXX.jpg    RGB sample used for training (on white / on document)
    rgba_XXXXXX.png   RGBA seal with transparent background (Sec. 1)
    mask_XXXXXX.png   binary seal mask          (segmentation label)
    meta_XXXXXX.txt   text + geometry           (OCR label / placement)
"""
from __future__ import annotations

import math
import os
import random
from typing import Iterable, Optional, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# ---------------------------------------------------------------------------
# primitives
# ---------------------------------------------------------------------------


def _five_point_star(outer_r: float, inner_r: float, points: int = 5,
                     rotation_deg: float = -90.0) -> np.ndarray:
    """Binary star mask of side ``2*outer_r + 4`` centred in the array."""
    side = int(2 * outer_r) + 4
    mask = np.zeros((side, side), dtype=np.uint8)
    cx = cy = side / 2.0
    pts = []
    for i in range(points * 2):
        r = outer_r if i % 2 == 0 else inner_r
        a = math.radians(rotation_deg + i * 180.0 / points)
        pts.append((int(cx + r * math.cos(a)), int(cy + r * math.sin(a))))
    cv2.fillPoly(mask, [np.array(pts, dtype=np.int32).reshape((-1, 1, 2))], 255)
    return mask


def _arc_text(draw: ImageDraw.ImageDraw, center: tuple, radius: float,
              text: str, font, start_angle: float = -90.0,
              max_span: float = 200.0) -> None:
    """Draw ``text`` character by character along an arc (degrees)."""
    cx, cy = center
    n = len(text)
    if n == 0:
        return
    span = min(max_span, n * 13.0)
    for i, ch in enumerate(text):
        a = math.radians(start_angle - span / 2 + span * i / max(n - 1, 1))
        draw.text((cx + radius * math.cos(a), cy + radius * math.sin(a)),
                  ch, font=font, anchor="mm")


def _load_font(font_path: Optional[str], font_size: int):
    if font_path and os.path.isfile(font_path):
        try:
            return ImageFont.truetype(font_path, font_size)
        except OSError:
            pass
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# seal layer
# ---------------------------------------------------------------------------


def draw_seal_layer(size: int, cx: float, cy: float, radius: float,
                    seal_text: str, color: tuple = (220, 30, 30),
                    opacity: float = 0.85, font_size: int = 18,
                    font_path: Optional[str] = None,
                    star_outer: float = 0.45) -> Image.Image:
    """Render one seal on a transparent ``size x size`` canvas."""
    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    for r, w in ((radius, max(2, int(radius * 0.035))),
                 (radius - max(3, radius * 0.06), max(1, int(radius * 0.018)))):
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=color, width=w)

    outer_r = radius * star_outer
    star = _five_point_star(outer_r, outer_r * 0.4)
    rgba = np.zeros((*star.shape, 4), dtype=np.uint8)
    rgba[star > 0] = (*color, 255)
    star_img = Image.fromarray(rgba, "RGBA")

    px = int(round(cx - star.shape[1] / 2))
    py = int(round(cy - star.shape[0] / 2))
    box = (max(0, px), max(0, py),
           min(size, px + star.shape[1]), min(size, py + star.shape[0]))
    if box[2] > box[0] and box[3] > box[1]:
        crop = star_img.crop((box[0] - px, box[1] - py,
                              box[2] - px, box[3] - py))
        layer.paste(crop, (box[0], box[1]), crop)

    font = _load_font(font_path, font_size)
    _arc_text(draw, (cx, cy), radius * 0.78, seal_text, font, start_angle=-90.0)

    if opacity < 1.0:
        layer.putalpha(layer.split()[3].point(lambda v: int(v * opacity)))
    return layer


# ---------------------------------------------------------------------------
# optional degradations (engineering extra, OFF by default)
# ---------------------------------------------------------------------------

DEGRADATIONS = ("blur", "rotate", "ink_dropout")


def apply_degradations(layer: Image.Image,
                       ops: Sequence[str] = ()) -> Image.Image:
    """Apply scan-like artefacts to an RGBA seal layer.

    Not part of the paper -- exposed through ``--degradations`` so that the
    synthetic side can be made harder without touching the algorithm.
    """
    for op in ops:
        if op == "blur":
            layer = layer.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.2)))
        elif op == "rotate":
            layer = layer.rotate(random.uniform(-4, 4), resample=Image.BICUBIC)
        elif op == "ink_dropout":
            arr = np.array(layer)
            h, w = arr.shape[:2]
            for _ in range(random.randint(3, 10)):
                x, y = random.randint(0, w - 1), random.randint(0, h - 1)
                r = random.randint(2, 7)
                arr[max(0, y - r):y + r, max(0, x - r):x + r, 3] = \
                    (arr[max(0, y - r):y + r, max(0, x - r):x + r, 3] * 0.2).astype(np.uint8)
            layer = Image.fromarray(arr, "RGBA")
        elif op:
            raise ValueError(f"unknown degradation '{op}'; "
                             f"choose from {DEGRADATIONS}")
    return layer


def _composite(layer: Image.Image, background: Image.Image) -> Image.Image:
    return Image.alpha_composite(background.convert("RGBA"), layer).convert("RGB")


def _mask_from(layer: Image.Image) -> np.ndarray:
    alpha = np.array(layer.split()[3])
    out = np.zeros(alpha.shape, dtype=np.uint8)
    out[alpha > 0] = 255
    return out


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------


def synthesize_seal_crop(size: int = 512, seal_text: str = "测试机构",
                         radius: Optional[int] = None,
                         jitter: int = 8,
                         degradations: Sequence[str] = (),
                         **kwargs) -> tuple[Image.Image, np.ndarray, Image.Image]:
    """Seal-region crop: returns ``(rgb_on_white, mask, rgba_layer)``."""
    cx = size / 2 + random.uniform(-jitter, jitter)
    cy = size / 2 + random.uniform(-jitter, jitter)
    r = radius or int(size * random.uniform(0.30, 0.38))
    layer = draw_seal_layer(size, cx, cy, r, seal_text, **kwargs)
    layer = apply_degradations(layer, degradations)
    white = Image.new("RGB", (size, size), (255, 255, 255))
    return _composite(layer, white), _mask_from(layer), layer


def synthesize_seal(doc: Image.Image, seal_text: str, cx: int, cy: int,
                    radius: int = 120,
                    degradations: Sequence[str] = (),
                    **kwargs) -> tuple[Image.Image, np.ndarray]:
    """Composite a seal onto a document page (``on_document`` mode)."""
    W, H = doc.size
    cx = int(max(radius + 5, min(W - radius - 5, cx)))
    cy = int(max(radius + 5, min(H - radius - 5, cy)))
    layer = draw_seal_layer(max(W, H), cx, cy, radius, seal_text, **kwargs)
    if layer.size != (W, H):
        layer = layer.crop((0, 0, W, H))
    layer = apply_degradations(layer, degradations)
    return _composite(layer, doc), _mask_from(layer)


def _random_seal_text() -> str:
    return random.choice([
        "深圳市科技创新委员会", "中国科学院深圳先进技术研究院",
        "华为技术有限公司", "腾讯科技（深圳）有限公司",
        "北京大学", "清华大学", "上海交通大学",
        "深圳市市场监督管理局", "国家税务总局深圳市税务局",
        "深圳市人民政府", "广东省高级人民法院",
    ])


def _list_images(directory: str) -> list[str]:
    found: list[str] = []
    for root, _, files in os.walk(directory):
        for f in sorted(files):
            if f.lower().endswith((".png", ".jpg", ".jpeg")):
                found.append(os.path.join(root, f))
    return found


def generate_seal_db(doc_dir: Optional[str], out_dir: str,
                     num_samples: int = 20000, mode: str = "crop",
                     size: int = 512,
                     font_path: Optional[str] = None,
                     degradations: Sequence[str] = (),
                     seed: int = 42) -> None:
    """Build a Seal-DB-style synthetic subset.

    Args:
        doc_dir: seal-free document images; required for ``mode='on_document'``.
        out_dir: destination directory.
        num_samples: number of samples.
        mode: ``'crop'`` (seal region only) or ``'on_document'``.
        size: canvas size for ``crop`` mode.
        font_path: optional TTF for Chinese glyphs.
        degradations: subset of :data:`DEGRADATIONS` (default: none).
        seed: RNG seed.
    """
    if mode not in ("crop", "on_document"):
        raise ValueError(f"mode must be 'crop' or 'on_document', got {mode!r}")

    random.seed(seed)
    np.random.seed(seed)
    os.makedirs(out_dir, exist_ok=True)

    docs: list[str] = []
    if mode == "on_document":
        if not doc_dir or not os.path.isdir(doc_dir):
            raise FileNotFoundError(
                f"mode='on_document' needs document images, got {doc_dir!r}")
        docs = _list_images(doc_dir)
        if not docs:
            raise ValueError(f"No document images found in {doc_dir}")

    print(f"[seal_synthesis] mode={mode} samples={num_samples} -> {out_dir}")
    font_size = max(10, int(size * 0.055))

    for i in range(num_samples):
        text = _random_seal_text()
        kwargs = dict(color=(220, 30, 30), opacity=random.uniform(0.75, 0.95),
                      font_size=font_size, font_path=font_path)

        if mode == "crop":
            rgb, mask, layer = synthesize_seal_crop(
                size=size, seal_text=text, degradations=degradations, **kwargs)
            meta = f"text={text}\nmode=crop\nsize={size}\n"
        else:
            doc = Image.open(docs[i % len(docs)]).convert("RGB")
            W, H = doc.size
            radius = random.randint(80, max(81, min(160, min(W, H) // 3)))
            cx = random.randint(radius + 5, max(radius + 6, W - radius - 5))
            cy = random.randint(radius + 5, max(radius + 6, H - radius - 5))
            rgb, mask = synthesize_seal(doc, text, cx, cy, radius=radius,
                                        degradations=degradations, **kwargs)
            layer = None
            meta = f"text={text}\nmode=on_document\ncx={cx}\ncy={cy}\nradius={radius}\n"

        rgb.save(os.path.join(out_dir, f"img_{i:06d}.jpg"), quality=95)
        Image.fromarray(mask).save(os.path.join(out_dir, f"mask_{i:06d}.png"))
        if layer is not None:
            layer.save(os.path.join(out_dir, f"rgba_{i:06d}.png"))
        with open(os.path.join(out_dir, f"meta_{i:06d}.txt"), "w",
                  encoding="utf-8") as fh:
            fh.write(meta)

        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{num_samples}")

    print("[seal_synthesis] done.")
