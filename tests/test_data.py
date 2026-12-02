"""Seal synthesis + dataset tests (no torch model, no network)."""
import os

import numpy as np
import pytest
from PIL import Image

from seal2real.data.datasets import FakeDataset, RealDataset, find_images, to_rgb
from seal2real.data.seal_synthesis import (apply_degradations, draw_seal_layer,
                                           generate_seal_db,
                                           synthesize_seal_crop)


def test_draw_seal_layer_has_transparent_background():
    layer = draw_seal_layer(128, 64, 64, 40, "测试", font_size=8, opacity=1.0)
    assert layer.size == (128, 128)
    assert layer.mode == "RGBA"
    alpha = np.array(layer.split()[3])
    assert alpha.max() == 255          # something was drawn
    assert alpha[0, 0] == 0            # corner stays transparent


def test_synthesize_seal_crop_shapes_and_mask():
    rgb, mask, layer = synthesize_seal_crop(size=128, seal_text="测试", radius=40,
                                            jitter=0)
    assert rgb.size == (128, 128) and rgb.mode == "RGB"
    assert mask.shape == (128, 128) and mask.dtype == np.uint8
    assert set(np.unique(mask)).issubset({0, 255})
    assert (mask > 0).sum() > 100      # seal visible
    assert layer.mode == "RGBA"


def test_degradations_are_optional_and_unknown_ops_raise():
    layer = draw_seal_layer(128, 64, 64, 40, "abc")
    for op in ("blur", "rotate", "ink_dropout"):
        out = apply_degradations(layer, [op])
        assert out.size == layer.size
    with pytest.raises(ValueError, match="unknown degradation"):
        apply_degradations(layer, ["nope"])


def test_generate_seal_db_crop_mode(work_dir):
    out = os.path.join(work_dir, "synth")
    generate_seal_db(None, out, num_samples=2, mode="crop", size=64)
    names = sorted(os.listdir(out))
    assert len([f for f in names if f.startswith("img_")]) == 2
    assert len([f for f in names if f.startswith("mask_")]) == 2
    assert len([f for f in names if f.startswith("meta_")]) == 2
    assert len([f for f in names if f.startswith("rgba_")]) == 2


def test_datasets_read_generated_arm(work_dir):
    out = os.path.join(work_dir, "synth")
    generate_seal_db(None, out, num_samples=3, mode="crop", size=64)
    ds = FakeDataset(out, size=32)
    # mask_/rgba_ sidecars must not be picked up as training samples
    assert len(ds) == 3
    img, label = ds[0]
    assert img.shape == (3, 32, 32)
    assert img.min() >= -1.0 and img.max() <= 1.0
    assert int(label) in (0, 1)

    real = RealDataset(out, size=32)
    assert real[0].shape == (3, 32, 32)


def test_to_rgb_composites_alpha_on_white():
    rgba = Image.new("RGBA", (8, 8), (255, 0, 0, 0))
    rgb = to_rgb(rgba)
    assert rgb.mode == "RGB"
    assert rgb.getpixel((0, 0)) == (255, 255, 255)
