#!/usr/bin/env python
"""Stage 2 -- Forger Network (paper Eq.3 - Eq.6).

Requires a finished Stage 1 (``outputs/stage1/final.pth``).

Phases (paper Sec. 2.3):
    A  content      Eq.4 only
    B  forger       Eq.5 = Eq.3 + w * Eq.4
    C  adversarial  Eq.5 for phi, and Eq.6 left term for T_f + theta

Examples
--------
    python scripts/run_stage2.py
    python scripts/run_stage2.py --stub --set stage2.train_steps=12 \
        --set stage2.content_steps=4 --set stage2.forger_steps=4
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
    ap.add_argument("--device", default=None)
    ap.add_argument("--stage1-ckpt", default=None)
    ap.add_argument("--stub", action="store_true")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--set", action="append", default=[],
                    metavar="SECTION.KEY=VALUE")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.set:
        override(cfg, args.set)
    if args.stub:
        cfg["sd"]["stub"] = True

    device = torch.device(args.device or
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[stage2] device={device} stub={cfg['sd']['stub']} "
          f"schedule={cfg['stage2']['content_steps']}/"
          f"{cfg['stage2']['forger_steps']}/{cfg['stage2']['train_steps']}")

    from seal2real.stage2_forger import Stage2Trainer
    Stage2Trainer(cfg, device, stage1_ckpt=args.stage1_ckpt,
                  resume=args.resume).run()


if __name__ == "__main__":
    main()
