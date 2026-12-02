"""Config loading / validation tests."""
import os

import pytest
import yaml

from seal2real.config import REPO_ROOT, load_config, override

DEFAULT = os.path.join(REPO_ROOT, "configs", "default.yaml")


def test_default_config_loads_and_paths_are_absolute():
    cfg = load_config(DEFAULT)
    for key in ("real_dir", "synthetic_seals", "out_dir", "realised_dir"):
        assert os.path.isabs(cfg["data"][key]), key
    assert cfg["sd"]["resolution"] % 8 == 0


def test_unknown_key_is_rejected(work_dir):
    with open(DEFAULT, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    raw["stage2"]["lr_forger_typo"] = 1e-3
    path = os.path.join(work_dir, "bad.yaml")
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(raw, fh)
    with pytest.raises(KeyError, match="lr_forger_typo"):
        load_config(path)


def test_deprecated_alpha_maps_to_w(work_dir):
    with open(DEFAULT, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    raw["stage2"].pop("w")
    raw["stage2"]["alpha"] = 0.7
    path = os.path.join(work_dir, "alpha.yaml")
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(raw, fh)
    cfg = load_config(path)
    assert cfg["stage2"]["w"] == pytest.approx(0.7)
    assert "alpha" not in cfg["stage2"]


def test_conflicting_alpha_and_w_raise(work_dir):
    with open(DEFAULT, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    raw["stage2"]["alpha"] = 0.1
    path = os.path.join(work_dir, "conflict.yaml")
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(raw, fh)
    with pytest.raises(ValueError, match="deprecated"):
        load_config(path)


def test_bad_stage2_schedule_is_rejected(work_dir):
    with open(DEFAULT, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    raw["stage2"]["content_steps"] = 9000
    raw["stage2"]["forger_steps"] = 9000
    raw["stage2"]["train_steps"] = 100
    path = os.path.join(work_dir, "schedule.yaml")
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(raw, fh)
    with pytest.raises(ValueError, match="schedule"):
        load_config(path)


def test_vgg_layer_and_weight_lengths_must_match(work_dir):
    with open(DEFAULT, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    raw["stage2"]["vgg_layer_weights"] = [1.0, 1.0]
    path = os.path.join(work_dir, "vgg.yaml")
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(raw, fh)
    with pytest.raises(ValueError, match="same length"):
        load_config(path)


def test_override_applies_and_validates():
    cfg = load_config(DEFAULT)
    override(cfg, ["stage2.content_steps=10", "sd.resolution=64"])
    assert cfg["stage2"]["content_steps"] == 10
    assert cfg["sd"]["resolution"] == 64
    with pytest.raises(ValueError):
        override(cfg, ["sd.resolution=65"])
