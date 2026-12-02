#!/usr/bin/env python
"""Inference: sample from the learned prompts, or realise a synthetic seal.

    python scripts/run_inference.py --mode real  --out outputs/gen_real.png
    python scripts/run_inference.py --mode fake  --out outputs/gen_fake.png
    python scripts/run_inference.py --mode forge \
        --input data/synthetic_seals/img_000001.jpg --out outputs/forged.png
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from seal2real.config import load_config, override  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--mode", choices=["real", "fake", "forge"], default="real")
    ap.add_argument("--input", default=None, help="required for --mode forge")
    ap.add_argument("--out", default="outputs/generated.png")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--device", default=None)
    ap.add_argument("--stub", action="store_true")
    ap.add_argument("--set", action="append", default=[],
                    metavar="SECTION.KEY=VALUE")
    args = ap.parse_args()

    if args.mode == "forge" and not args.input:
        ap.error("--input is required for --mode forge")

    cfg = load_config(args.config)
    if args.set:
        override(cfg, args.set)
    if args.stub:
        cfg["sd"]["stub"] = True
    device = torch.device(args.device or
                          ("cuda" if torch.cuda.is_available() else "cpu"))

    from seal2real.inference import Seal2RealInference
    model = Seal2RealInference(cfg, device)

    if args.mode == "forge":
        out = model.forge(Image.open(args.input))
    else:
        out = model.generate(use_real=(args.mode == "real"),
                             num_steps=args.steps)[0]

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out.save(args.out)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
