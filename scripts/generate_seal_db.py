#!/usr/bin/env python
"""Build the synthetic half of Seal-DB with the traditional seal renderer.

    # seal-region crops (matches datasets of already-cropped seals)
    python scripts/generate_seal_db.py --num 10000 --mode crop

    # seals composited onto seal-free document pages
    python scripts/generate_seal_db.py --num 10000 --mode on_document \
        --doc-dir data/documents

Optional scan-like artefacts (engineering extra, off by default):
    --degradations blur rotate ink_dropout
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from seal2real.config import load_config  # noqa: E402
from seal2real.data.seal_synthesis import (DEGRADATIONS,  # noqa: E402
                                           generate_seal_db)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default=None,
                    help="output dir (default: data.synthetic_seals)")
    ap.add_argument("--doc-dir", default=None,
                    help="seal-free pages (default: data.documents)")
    ap.add_argument("--num", type=int, default=10000)
    ap.add_argument("--mode", choices=["crop", "on_document"], default="crop")
    ap.add_argument("--size", type=int, default=None,
                    help="canvas size for crop mode (default: sd.resolution)")
    ap.add_argument("--font", default=None, help="TTF path for Chinese glyphs")
    ap.add_argument("--degradations", nargs="*", default=[],
                    metavar="OP",
                    help=f"any of {list(DEGRADATIONS)} (default: none)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = args.out or cfg["data"]["synthetic_seals"]
    doc_dir = args.doc_dir or cfg["data"]["documents"]
    size = args.size or int(cfg["sd"]["resolution"])

    generate_seal_db(doc_dir=doc_dir, out_dir=out, num_samples=args.num,
                     mode=args.mode, size=size, font_path=args.font,
                     degradations=tuple(args.degradations), seed=args.seed)


if __name__ == "__main__":
    main()
