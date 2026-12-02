"""Pytest bootstrap.

The DSH sandbox on this machine has no usable system temp directory, so
``tempfile`` is redirected into ``tests/_artifacts`` before any test runs and
the ``work_dir`` fixture hands out per-test subdirectories there.
"""
import os
import shutil
import sys
import tempfile
import uuid

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

_ARTIFACTS = os.path.join(ROOT, "tests", "_artifacts")
os.makedirs(_ARTIFACTS, exist_ok=True)
tempfile.tempdir = _ARTIFACTS          # sandbox-safe

import torch  # noqa: E402

torch.set_num_threads(1)


@pytest.fixture()
def work_dir():
    path = os.path.join(_ARTIFACTS, uuid.uuid4().hex[:8])
    os.makedirs(path, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


@pytest.fixture()
def tiny_data(work_dir):
    """A 6-sample Seal-DB subset: synthetic crops + 'real' images."""
    from seal2real.data.seal_synthesis import generate_seal_db

    synth = os.path.join(work_dir, "synthetic")
    real = os.path.join(work_dir, "real")
    docs = os.path.join(work_dir, "docs")
    os.makedirs(real, exist_ok=True)
    os.makedirs(docs, exist_ok=True)

    generate_seal_db(None, synth, num_samples=6, mode="crop", size=32)
    for name in sorted(os.listdir(synth))[:6]:
        if name.startswith("img_"):
            shutil.copy2(os.path.join(synth, name),
                         os.path.join(real, name.replace("img_", "r_")))
    return {"synthetic": synth, "real": real, "documents": docs,
            "out": os.path.join(work_dir, "outputs")}


@pytest.fixture()
def tiny_cfg(work_dir, tiny_data):
    """Default config with the CPU stub backend and a 6-step schedule."""
    from seal2real.config import load_config

    cfg = load_config(os.path.join(ROOT, "configs", "default.yaml"))
    cfg["sd"].update(stub=True, resolution=32, precision="fp32")
    cfg["data"].update(
        real_dir=tiny_data["real"],
        synthetic_seals=tiny_data["synthetic"],
        documents=tiny_data["documents"],
        realised_dir=os.path.join(tiny_data["out"], "realised"),
        out_dir=tiny_data["out"],
    )
    cfg["stage1"].update(batch_size=2, num_workers=0, train_steps=3,
                         prompt_steps_per_unet=1, save_every=2,
                         vis_every=1000, vis_steps=2)
    cfg["stage2"].update(batch_size=2, num_workers=0, content_steps=2,
                         forger_steps=2, train_steps=6, adv_every=1,
                         unet_base_channels=8, vgg_pretrained=False,
                         save_every=1000, vis_every=1000)
    cfg["downstream"].update(image_size=32, batch_size=2)
    return cfg
