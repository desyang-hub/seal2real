#!/usr/bin/env python
"""Run Stage 2 — Forger Network training.

Requires Stage-1 to have finished (outputs/stage1/final.pth).

Usage:
    python scripts/run_stage2.py --config configs/default.yaml
"""
import argparse
import os
import yaml
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--device", default=None)
    ap.add_argument("--steps", type=int, default=None)
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.steps is not None:
        cfg["stage2"]["train_steps"] = args.steps

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[stage2] device={device}")

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for key in ("real_dir", "synthetic_seals", "documents", "out_dir"):
        p = cfg["data"][key]
        if not os.path.isabs(p):
            cfg["data"][key] = os.path.join(root, p)

    from seal2real.stage2_forger import Stage2Trainer
    trainer = Stage2Trainer(cfg, device)
    trainer.run()


if __name__ == "__main__":
    main()
