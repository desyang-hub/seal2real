#!/usr/bin/env python
"""Generate seal images with the trained Seal2Real model.

Usage:
    # generate a "real-looking" seal document
    python scripts/run_inference.py --mode real --out outputs/gen_real.jpg

    # generate a "fake" seal document
    python scripts/run_inference.py --mode fake --out outputs/gen_fake.jpg

    # forge a synthetic seal image
    python scripts/run_inference.py --mode forge \
        --input data/synthetic_seals/some.jpg --out outputs/forged.jpg
"""
import argparse
import os
import yaml
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--mode", choices=["real", "fake", "forge"], default="real")
    ap.add_argument("--input", default=None, help="for forge mode")
    ap.add_argument("--out", default="outputs/generated.jpg")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for key in ("out_dir",):
        if not os.path.isabs(cfg["data"][key]):
            cfg["data"][key] = os.path.join(root, cfg["data"][key])

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    s1_ckpt = os.path.join(cfg["data"]["out_dir"], "stage1", "final.pth")
    s2_ckpt = os.path.join(cfg["data"]["out_dir"], "stage2", "forger_final.pth")

    from seal2real.inference import Seal2RealInference
    model = Seal2RealInference(cfg, device, s1_ckpt, s2_ckpt)

    if args.mode == "forge":
        from PIL import Image
        img = Image.open(args.input)
        out = model.forge(img)
    else:
        images = model.generate(use_real=(args.mode == "real"), num_steps=args.steps)
        out = images[0]

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out.save(args.out)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
