#!/usr/bin/env python
"""Stage 1 -- Prompt Prior Learning (paper Eq.1 and Eq.2).

Examples
--------
    python scripts/run_stage1.py
    python scripts/run_stage1.py --set sd.local_path=/models/sd2-base
    python scripts/run_stage1.py --stub --steps 4          # CPU smoke test
    python scripts/run_stage1.py --resume outputs/stage1/final.pth
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from seal2real.config import load_config, override  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--device", default=None, help="cuda | cpu")
    ap.add_argument("--steps", type=int, default=None,
                    help="override stage1.train_steps")
    ap.add_argument("--stub", action="store_true",
                    help="use the CPU-only stub backend (no diffusers needed)")
    ap.add_argument("--resume", default=None, help="checkpoint to resume from")
    ap.add_argument("--set", action="append", default=[],
                    metavar="SECTION.KEY=VALUE", help="override a config value")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.set:
        override(cfg, args.set)
    if args.stub:
        cfg["sd"]["stub"] = True
    if args.steps is not None:
        cfg["stage1"]["train_steps"] = int(args.steps)

    device = torch.device(args.device or
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[stage1] device={device} stub={cfg['sd']['stub']} "
          f"steps={cfg['stage1']['train_steps']} res={cfg['sd']['resolution']}")

    from seal2real.stage1_prompt_learning import Stage1Trainer
    Stage1Trainer(cfg, device, resume=args.resume).run()


if __name__ == "__main__":
    main()
