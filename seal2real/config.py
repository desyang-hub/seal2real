"""Config loading + validation.

``load_config`` is the single entry point used by every script.  It

  * reads the YAML,
  * rejects unknown keys (typos silently ignored are a common source of
    "the paper said X but the run used Y"),
  * maps the deprecated ``stage2.alpha`` onto Eq.5's ``w``,
  * resolves relative paths against the repository root,
  * validates the three-phase Stage-2 schedule and the Eq.4 layer weights.
"""
from __future__ import annotations

import os
from typing import Any, Iterable

import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_PATH_KEYS = ("real_dir", "synthetic_seals", "documents", "realised_dir", "out_dir")

# section -> allowed keys.  Anything else is an error.
_SCHEMA: dict[str, tuple[str, ...]] = {
    "data": _PATH_KEYS,
    "sd": ("model_id", "local_path", "resolution", "precision", "stub"),
    "stage1": ("real_prompt_init", "fake_prompt_init", "lr_prompt", "lr_unet",
               "scheduler", "batch_size", "num_workers", "train_steps",
               "prompt_steps_per_unet", "grad_clip", "save_every",
               "vis_every", "vis_steps"),
    "stage2": ("unet_base_channels", "unet_depths", "lr_forger",
               "lr_prompt_adv", "lr_sd_adv", "batch_size", "num_workers",
               "content_steps", "forger_steps", "train_steps", "w", "alpha",
               "adv_weight", "adv_every", "content_pixel_weight",
               "vgg_layer_ids", "vgg_layer_weights", "vgg_pretrained",
               "grad_clip", "save_every", "vis_every"),
    "downstream": ("train_ratio", "image_size", "batch_size", "segmentation",
                   "authenticity", "ocr"),
}

_REQUIRED = {
    "data": ("real_dir", "synthetic_seals", "out_dir"),
    "sd": ("model_id", "resolution"),
    "stage1": ("train_steps", "lr_prompt", "lr_unet"),
    "stage2": ("train_steps", "lr_forger", "w"),
}


def _check_keys(cfg: dict[str, Any]) -> None:
    for section, allowed in _SCHEMA.items():
        if section not in cfg:
            raise KeyError(f"config is missing section '{section}'")
        if not isinstance(cfg[section], dict):
            raise TypeError(f"config section '{section}' must be a mapping")
        unknown = sorted(set(cfg[section]) - set(allowed))
        if unknown:
            raise KeyError(
                f"unknown key(s) in '{section}': {unknown}; "
                f"allowed: {sorted(allowed)}")
    extra_sections = sorted(set(cfg) - set(_SCHEMA))
    if extra_sections:
        raise KeyError(f"unknown config section(s): {extra_sections}")


def _check_required(cfg: dict[str, Any]) -> None:
    for section, keys in _REQUIRED.items():
        for key in keys:
            if key not in cfg[section]:
                raise KeyError(f"config is missing '{section}.{key}'")


def _migrate_deprecated(cfg: dict[str, Any]) -> None:
    s2 = cfg["stage2"]
    if "alpha" in s2:
        if "w" in s2 and float(s2["w"]) != float(s2["alpha"]):
            raise ValueError(
                "stage2.alpha is deprecated in favour of Eq.5's `w`; both are "
                f"present with different values ({s2['alpha']} vs {s2['w']})")
        s2["w"] = s2.pop("alpha")


def _resolve_paths(cfg: dict[str, Any], root: str) -> None:
    for key in _PATH_KEYS:
        value = cfg["data"].get(key)
        if value and not os.path.isabs(value):
            cfg["data"][key] = os.path.join(root, value)
    local = cfg["sd"].get("local_path")
    if local and not os.path.isabs(local):
        cfg["sd"]["local_path"] = os.path.join(root, local)
    else:
        cfg["sd"].setdefault("local_path", None)


def _validate_values(cfg: dict[str, Any]) -> None:
    res = int(cfg["sd"]["resolution"])
    if res % 8:
        raise ValueError(f"sd.resolution must be divisible by 8, got {res}")
    cfg["sd"]["resolution"] = res

    s2 = cfg["stage2"]
    a, b, c = (int(s2["content_steps"]), int(s2["forger_steps"]),
               int(s2["train_steps"]))
    if not (0 <= a <= a + b <= c):
        raise ValueError(
            "stage2 schedule must satisfy content_steps <= "
            "content_steps+forger_steps <= train_steps, got "
            f"{a}, {a + b}, {c}")
    if int(s2["adv_every"]) < 1:
        raise ValueError("stage2.adv_every must be >= 1")

    ids = list(s2["vgg_layer_ids"])
    weights = list(s2["vgg_layer_weights"])
    if len(ids) != len(weights):
        raise ValueError(
            f"vgg_layer_ids ({len(ids)}) and vgg_layer_weights ({len(weights)}) "
            "must have the same length (Eq.4 sums one term per layer)")
    if any(int(i) < 0 for i in ids):
        raise ValueError(f"vgg_layer_ids must be non-negative, got {ids}")


def load_config(path: str, root: str | None = None) -> dict[str, Any]:
    """Load, validate and normalise a Seal2Real config file."""
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise TypeError(f"{path} did not parse to a mapping")

    _check_keys(cfg)
    _migrate_deprecated(cfg)          # alpha -> w, before the required-key check
    _check_required(cfg)
    _resolve_paths(cfg, root or REPO_ROOT)
    _validate_values(cfg)
    return cfg


def override(cfg: dict[str, Any], dotted: Iterable[str]) -> dict[str, Any]:
    """Apply ``section.key=value`` overrides (values parsed with yaml scalars)."""
    for item in dotted:
        if "=" not in item:
            raise ValueError(f"override {item!r} is not of the form key=value")
        key, raw = item.split("=", 1)
        node: Any = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            if part not in node:
                raise KeyError(f"unknown config path: {key}")
            node = node[part]
        if parts[-1] not in node:
            raise KeyError(f"unknown config key: {key}")
        node[parts[-1]] = yaml.safe_load(raw)
    _validate_values(cfg)
    return cfg
