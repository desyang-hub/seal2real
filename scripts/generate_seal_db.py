#!/usr/bin/env python
"""Generate a synthetic Seal-DB from seal-free document images.

Usage:
    python scripts/generate_seal_db.py \
        --doc-dir data/documents \
        --out data/synthetic_seals \
        --num 20000
"""
import argparse
import os
import yaml
from seal2real.data.seal_synthesis import generate_seal_db


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc-dir", default="data/documents")
    ap.add_argument("--out", default="data/synthetic_seals")
    ap.add_argument("--num", type=int, default=20000)
    ap.add_argument("--font", default=None,
                    help="optional TTF path for Chinese text (e.g. C:/Windows/Fonts/simsun.ttc)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    doc_dir = args.doc_dir if os.path.isabs(args.doc_dir) else os.path.join(root, args.doc_dir)
    out = args.out if os.path.isabs(args.out) else os.path.join(root, args.out)

    generate_seal_db(doc_dir, out, num_samples=args.num,
                     font_path=args.font, seed=args.seed)


if __name__ == "__main__":
    main()
