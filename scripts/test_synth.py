#!/usr/bin/env python
"""Quick smoke-test for the seal synthesis module (no torch needed)."""
import os
import sys
import importlib.util

# load seal_synthesis directly to avoid triggering data/__init__ (which imports torch)
_here = os.path.dirname(os.path.abspath(__file__))
_mod_path = os.path.join(_here, "..", "seal2real", "data", "seal_synthesis.py")
spec = importlib.util.spec_from_file_location("ss", _mod_path)
ss = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ss)

from PIL import Image, ImageDraw

# just verify the synthesis logic; save to /dev/null equivalent
out_dir = None

# create a dummy document
doc = Image.new("RGB", (512, 512), "white")
d = ImageDraw.Draw(doc)
for i in range(10):
    d.rectangle([50, 60 + i * 40, 460, 75 + i * 40], outline="gray")

img, mask = ss.synthesize_seal(doc, "TestOrg", 256, 256, radius=100)
print(f"synthesis OK, mask pixels = {(mask // 255).sum()}")
print(f"output image size = {img.size}, dtype = {img.mode}")
# also test the full generate_seal_db function signature
print("generate_seal_db available:", hasattr(ss, "generate_seal_db"))
