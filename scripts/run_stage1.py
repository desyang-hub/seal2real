#!/usr/bin/env python
"""Run Stage 1 — Prompt Prior Learning.

Usage:
    python scripts/run_stage1.py --config configs/default.yaml
    python scripts/run_stage1.py --device cpu          # tiny demo
"""
import argparse
import os
import sys
import yaml
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--device", default=None,
                    help="cuda / cpu (default: cuda if available)")
    ap.add_argument("--steps", type=int, default=None,
                    help="override stage1.train_steps")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.steps is not None:
        cfg["stage1"]["train_steps"] = args.steps

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[stage1] device={device}")

    # resolve relative data paths against repo root
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for key in ("real_dir", "synthetic_seals", "documents", "out_dir"):
        p = cfg["data"][key]
        if not os.path.isabs(p):
            cfg["data"][key] = os.path.join(root, p)

    from seal2real.stage1_prompt_learning import Stage1Trainer
    trainer = Stage1Trainer(cfg, device)
    trainer.run()


if __name__ == "__main__":
    main()
