#!/usr/bin/env python
"""Create and validate the data/ layout expected by the training scripts.

    data/
      real_seals/        real seal images, no annotations   (Stage 1 + Eq.6)
      synthetic_seals/   traditionally synthesised seals    (Stage 1 + Stage 2)
      documents/         seal-free pages                     (on_document mode)

Run this once after cloning; the training scripts refuse to start with a
missing or empty directory.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from seal2real.config import load_config  # noqa: E402
from seal2real.data.datasets import find_images  # noqa: E402

REQUIRED = ("real_dir", "synthetic_seals")
OPTIONAL = ("documents",)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--make", action="store_true",
                    help="create the directories if they do not exist")
    ap.add_argument("--min-images", type=int, default=1,
                    help="minimum images required in each required directory")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ok = True

    for key in REQUIRED + OPTIONAL:
        path = cfg["data"][key]
        required = key in REQUIRED
        if not os.path.isdir(path):
            if args.make:
                os.makedirs(path, exist_ok=True)
                print(f"created  {path}")
            elif required:
                print(f"MISSING  {path}   (required: {key})")
                ok = False
            else:
                print(f"missing  {path}   (optional: {key})")
            continue
        try:
            count = len(find_images(path))
        except FileNotFoundError:
            count = 0
        flag = "ok     "
        if required and count < args.min_images:
            flag = "EMPTY  "
            ok = False
        print(f"{flag} {path}  ({count} images)")

    os.makedirs(cfg["data"]["out_dir"], exist_ok=True)
    print(f"ok      {cfg['data']['out_dir']}")

    if not ok:
        print("\nplace your images in the directories above (see README.md)")
        sys.exit(1)
    print("\ndata layout looks good.")


if __name__ == "__main__":
    main()
