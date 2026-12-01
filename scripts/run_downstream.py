#!/usr/bin/env python
"""Evaluate downstream tasks (paper Table 2).

Trains & evaluates three models on the synthetic Seal-DB:
  1. Seal segmentation      (U-Net, MIOU)
  2. Authenticity verify    (CLIP + linear probe, Accuracy)
  3. OCR under seal         (CNN classifier, Accuracy)

Usage:
    python scripts/run_downstream.py --config configs/default.yaml
"""
import argparse
import os
import random
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, random_split
from PIL import Image
import numpy as np


# ---------------------------------------------------------------------------
# datasets that pair image + mask + label
# ---------------------------------------------------------------------------

class SealDBDataset(Dataset):
    """Reads img_*.jpg / mask_*.png / meta_*.txt from a Seal-DB dir."""

    def __init__(self, db_dir: str, size: int = 256):
        self.size = size
        self.items = []
        for f in sorted(os.listdir(db_dir)):
            if f.startswith("img_") and f.endswith(".jpg"):
                base = f[:-4]
                img_p = os.path.join(db_dir, f)
                mask_p = os.path.join(db_dir, f"mask_{base}.png")
                meta_p = os.path.join(db_dir, f"meta_{base}.txt")
                if os.path.isfile(mask_p) and os.path.isfile(meta_p):
                    text = ""
                    with open(meta_p, encoding="utf-8") as fh:
                        for line in fh:
                            if line.startswith("text="):
                                text = line[5:].strip()
                    self.items.append((img_p, mask_p, text))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        img_p, mask_p, text = self.items[idx]
        img = Image.open(img_p).convert("RGB").resize((self.size, self.size))
        mask = Image.open(mask_p).convert("L").resize((self.size, self.size))
        arr_img = np.asarray(img, dtype=np.float32) / 255.0
        arr_mask = np.asarray(mask, dtype=np.float32) / 255.0
        label = 1 if "real" in img_p.lower() else 0
        # simple char-level target (first char index, for the toy OCR)
        char_idx = ord(text[0]) if text else 0
        return (torch.from_numpy(arr_img).permute(2, 0, 1),
                torch.from_numpy(arr_mask),
                torch.tensor(label, dtype=torch.long),
                torch.tensor(char_idx))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--db", default=None,
                    help="Seal-DB directory (default: data/synthetic_seals)")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    db_dir = args.db or os.path.join(root, cfg["data"]["synthetic_seals"])
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[downstream] db={db_dir}  device={device}")

    ds = SealDBDataset(db_dir, size=256)
    n_val = max(1, int(len(ds) * 0.2))
    train_ds, val_ds = random_split(ds, [len(ds) - n_val, n_val],
                                    generator=torch.Generator().manual_seed(42))
    train_dl = DataLoader(train_ds, batch_size=4, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=4)

    # ---- 1. segmentation ----
    from seal2real.downstream.segmentation import SealSegmentationUNet, miou
    seg = SealSegmentationUNet().to(device)
    opt = torch.optim.Adam(seg.parameters(), lr=1e-4)
    for ep in range(args.epochs):
        seg.train()
        for img, mask, _, _ in train_dl:
            img, mask = img.to(device), mask.to(device)
            pred = seg(img)
            loss = nn.functional.binary_cross_entropy_with_logits(
                torch.log(pred / (1 - pred + 1e-8) + 1e-8), mask)
            opt.zero_grad(); loss.backward(); opt.step()
        seg.eval()
        with torch.no_grad():
            ious = []
            for img, mask, _, _ in val_dl:
                p = torch.sigmoid(seg(img.to(device)))
                ious.append(miou(p, mask.to(device)))
        print(f"  seg  epoch {ep}: MIOU={np.mean(ious):.4f}")

    # ---- 2. authenticity ----
    from seal2real.downstream.authenticity import CLIPAuthenticityClassifier, accuracy
    try:
        clf = CLIPAuthenticityClassifier().to(device)
        opt2 = torch.optim.Adam(clf.head.parameters(), lr=1e-3)
        for ep in range(args.epochs):
            clf.train()
            for img, _, label, _ in train_dl:
                logits = clf(img.to(device))
                loss = nn.functional.binary_cross_entropy_with_logits(
                    logits, label.float().to(device))
                opt2.zero_grad(); loss.backward(); opt2.step()
            clf.eval()
            with torch.no_grad():
                preds, labs = [], []
                for img, _, label, _ in val_dl:
                    preds.append(clf(img.to(device)))
                    labs.append(label)
                preds = torch.cat(preds); labs = torch.cat(labs)
            print(f"  auth epoch {ep}: Acc={accuracy(preds, labs):.4f}")
    except Exception as e:
        print(f"  [auth] skipped: {e}")

    # ---- 3. OCR (toy) ----
    from seal2real.downstream.ocr import SimpleOCR, ocr_accuracy
    ocr = SimpleOCR(num_classes=256).to(device)
    opt3 = torch.optim.Adam(ocr.parameters(), lr=1e-3)
    for ep in range(args.epochs):
        ocr.train()
        for img, _, _, char in train_dl:
            loss = nn.functional.cross_entropy(ocr(img.to(device)), char.to(device))
            opt3.zero_grad(); loss.backward(); opt3.step()
        ocr.eval()
        with torch.no_grad():
            preds, labs = [], []
            for img, _, _, char in val_dl:
                preds.append(ocr(img.to(device)).argmax(-1))
                labs.append(char)
            preds = torch.cat(preds); labs = torch.cat(labs)
        print(f"  ocr  epoch {ep}: Acc={ocr_accuracy(preds, labs):.4f}")

    print("[downstream] done.")


if __name__ == "__main__":
    main()
