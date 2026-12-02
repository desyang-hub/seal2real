#!/usr/bin/env python
"""Reproduce the paper's Table 2 protocol (p.17).

Two training arms of **identical size and identical splits**:

    A  traditional synthetic seals          data/synthetic_seals
    B  the same seals run through f_phi     outputs/realised

Three downstream tasks are trained on each arm and evaluated on the same
held-out data:

    seal segmentation      U-Net            MIOU
    authenticity           CLIP + probe     Accuracy
    text under seal        CRNN + CTC       Accuracy (1 - CER)

Paper reference values (Table 2): 78.3 / 91.5 MIOU, 85.63 / 90.23 Acc,
75.34 / 81.59 Acc.

    python scripts/run_downstream.py
    python scripts/run_downstream.py --limit 200 --epochs 2      # quick check
    python scripts/run_downstream.py --rebuild-realised
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from typing import Sequence

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from torch.utils.data import DataLoader, Dataset, Subset  # noqa: E402
import torchvision.transforms as T  # noqa: E402

from seal2real.config import load_config, override  # noqa: E402
from seal2real.data.datasets import to_rgb  # noqa: E402

PAPER_TABLE2 = {
    "segmentation": (78.3, 91.5),
    "authenticity": (85.63, 90.23),
    "ocr": (75.34, 81.59),
}


# ---------------------------------------------------------------------------
# datasets
# ---------------------------------------------------------------------------

def _read_meta(path: str) -> str:
    text = ""
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("text="):
                    text = line[5:].strip()
    return text


def scan_arm(directory: str, limit: int | None = None) -> list[dict]:
    """Collect (image, mask, text) triples for one arm."""
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"dataset arm not found: {directory}")
    items = []
    for name in sorted(os.listdir(directory)):
        if not (name.startswith("img_") and name.lower().endswith((".jpg", ".png"))):
            continue
        stem = os.path.splitext(name)[0][4:]       # "img_000001" -> "000001"
        items.append({
            "image": os.path.join(directory, name),
            "mask": os.path.join(directory, f"mask_{stem}.png"),
            "text": _read_meta(os.path.join(directory, f"meta_{stem}.txt")),
        })
        if limit is not None and len(items) >= limit:
            break
    if not items:
        raise ValueError(f"no img_* samples found in {directory}")
    return items


def scan_images(directory: str, limit: int | None = None) -> list[dict]:
    """Collect images from a directory with arbitrary file names.

    Used for the *real* arm, where samples carry no mask and no text label.
    """
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"image directory not found: {directory}")
    items = []
    for name in sorted(os.listdir(directory)):
        if not name.lower().endswith((".png", ".jpg", ".jpeg")):
            continue
        items.append({"image": os.path.join(directory, name),
                      "mask": "", "text": ""})
        if limit is not None and len(items) >= limit:
            break
    return items


def collect_charset(items: Sequence[dict]) -> str:
    chars = set()
    for it in items:
        chars.update(it["text"])
    chars.discard(" ")
    return "".join(sorted(chars))


class _Base(Dataset):
    def __init__(self, items: Sequence[dict]):
        self.items = list(items)

    def __len__(self) -> int:
        return len(self.items)


class SegDataset(_Base):
    def __init__(self, items, size: int):
        super().__init__(items)
        self.size = size
        self.img_tf = T.Compose([T.Resize((size, size)), T.ToTensor()])
        self.mask_tf = T.Compose([T.Resize((size, size)), T.ToTensor()])

    def __getitem__(self, idx):
        it = self.items[idx]
        img = self.img_tf(to_rgb(Image.open(it["image"])))
        mask = self.mask_tf(Image.open(it["mask"]).convert("L"))
        return img, mask


class AuthDataset(_Base):
    def __init__(self, items, size: int, label: int):
        super().__init__(items)
        self.label = label
        self.tf = T.Compose([T.Resize((size, size)), T.ToTensor(),
                             T.Normalize([0.5] * 3, [0.5] * 3)])

    def __getitem__(self, idx):
        img = self.tf(to_rgb(Image.open(self.items[idx]["image"])))
        return img, torch.tensor(self.label, dtype=torch.float32)


class OCRDataset(_Base):
    def __init__(self, items, height: int = 32, width: int = 128):
        super().__init__(items)
        self.tf = T.Compose([T.Resize((height, width)), T.ToTensor(),
                             T.Normalize([0.5] * 3, [0.5] * 3)])

    def __getitem__(self, idx):
        it = self.items[idx]
        return self.tf(to_rgb(Image.open(it["image"]))), it["text"]


def _ocr_collate(batch):
    imgs = torch.stack([b[0] for b in batch])
    return imgs, [b[1] for b in batch]


# ---------------------------------------------------------------------------
# splits (shared between arms so the comparison is apples-to-apples)
# ---------------------------------------------------------------------------

def split_indices(n: int, ratio: float, seed: int = 42):
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    cut = max(1, int(n * ratio))
    return idx[:cut], idx[cut:] or idx[:1]


# ---------------------------------------------------------------------------
# task runners
# ---------------------------------------------------------------------------

def run_segmentation(train_items, val_items, cfg, device) -> float | None:
    from seal2real.downstream.segmentation import SealSegmentationUNet, miou

    train_items = [it for it in train_items if os.path.isfile(it["mask"])]
    val_items = [it for it in val_items if os.path.isfile(it["mask"])]
    if not train_items or not val_items:
        print("    seg skipped (no mask_*.png labels in this arm)")
        return None
    d = cfg["downstream"]
    size = int(d["image_size"])
    ds = d["segmentation"]
    model = SealSegmentationUNet(base=int(ds["base_channels"])).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(ds["lr"]))
    train_dl = DataLoader(SegDataset(train_items, size), batch_size=int(d["batch_size"]),
                          shuffle=True, drop_last=False)
    val_dl = DataLoader(SegDataset(val_items, size), batch_size=int(d["batch_size"]))

    for epoch in range(int(ds["epochs"])):
        model.train()
        for img, mask in train_dl:
            img, mask = img.to(device), mask.to(device)
            loss = F.binary_cross_entropy_with_logits(model(img), mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            scores = [miou(model(img.to(device)), mask.to(device))
                      for img, mask in val_dl]
        print(f"    seg  epoch {epoch + 1}/{ds['epochs']}: MIOU={np.mean(scores) * 100:.2f}")
    return float(np.mean(scores) * 100)


def run_authenticity(train_items, val_items, real_items, cfg, device) -> float | None:
    from seal2real.downstream.authenticity import (CLIPAuthenticityClassifier,
                                                   accuracy)

    d = cfg["downstream"]
    ds = d["authenticity"]
    try:
        model = CLIPAuthenticityClassifier(ds["clip_model"]).to(device)
    except Exception as exc:                       # pragma: no cover - env dependent
        print(f"    auth skipped (CLIP unavailable: {exc})")
        return None

    size = int(d["image_size"])
    train_ds = torch.utils.data.ConcatDataset([
        AuthDataset(real_items, size, label=1),
        AuthDataset(train_items, size, label=0),
    ])
    val_ds = torch.utils.data.ConcatDataset([
        AuthDataset(real_items, size, label=1),
        AuthDataset(val_items, size, label=0),
    ])
    opt = torch.optim.Adam(model.head.parameters(), lr=float(ds["lr"]))
    train_dl = DataLoader(train_ds, batch_size=int(d["batch_size"]), shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=int(d["batch_size"]))

    acc = 0.0
    for epoch in range(int(ds["epochs"])):
        model.train()
        for img, label in train_dl:
            logits = model(img.to(device))
            loss = F.binary_cross_entropy_with_logits(logits, label.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            logits = torch.cat([model(img.to(device)) for img, _ in val_dl])
            labels = torch.cat([label for _, label in val_dl])
        acc = accuracy(logits, labels) * 100
        print(f"    auth epoch {epoch + 1}/{ds['epochs']}: Acc={acc:.2f}")
    return acc


def run_ocr(train_items, val_items, charset, cfg, device) -> float | None:
    from seal2real.downstream.ocr import (CRNN, char_accuracy, ctc_loss,
                                          encode_text, greedy_decode)

    d = cfg["downstream"]
    ds = d["ocr"]
    if str(ds.get("backend", "crnn")).lower() == "swin":
        raise NotImplementedError(
            "downstream.ocr.backend='swin' is not implemented; the paper uses "
            "SwinTextSpotter. Use 'crnn' and treat the numbers as not "
            "comparable with Table 2.")

    model = CRNN(num_classes=len(charset)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(ds["lr"]))
    train_dl = DataLoader(OCRDataset(train_items), batch_size=int(d["batch_size"]),
                          shuffle=True, collate_fn=_ocr_collate)
    val_dl = DataLoader(OCRDataset(val_items), batch_size=int(d["batch_size"]),
                        collate_fn=_ocr_collate)

    acc = 0.0
    for epoch in range(int(ds["epochs"])):
        model.train()
        for img, texts in train_dl:
            targets = [encode_text(t, charset) for t in texts]
            if not any(len(t) for t in targets):
                continue
            loss = ctc_loss(model(img.to(device)), targets)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            preds, refs = [], []
            for img, texts in val_dl:
                preds.extend(greedy_decode(model(img.to(device)), charset))
                refs.extend(texts)
        acc = char_accuracy(preds, refs) * 100
        print(f"    ocr  epoch {epoch + 1}/{ds['epochs']}: Acc={acc:.2f}")
    return acc


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

def write_report(path: str, results: dict, cfg: dict, n_train: int) -> None:
    lines = [
        "# Seal2Real -- Table 2 reproduction",
        "",
        f"* training samples per arm: {n_train}",
        f"* synthetic arm: `{cfg['data']['synthetic_seals']}`",
        f"* realised arm : `{cfg['data']['realised_dir']}`",
        f"* real images  : `{cfg['data']['real_dir']}`",
        f"* OCR backend  : `{cfg['downstream']['ocr']['backend']}` "
        "(paper uses SwinTextSpotter -- not comparable)",
        "",
        "| Task | Metric | Traditional | Seal2Real | Paper: traditional | Paper: Seal2Real |",
        "|---|---|---|---|---|---|",
    ]
    specs = [("segmentation", "MIOU (%)"),
             ("authenticity", "Accuracy (%)"),
             ("ocr", "Accuracy (%)")]
    for key, metric in specs:
        a, b = results.get(key, (None, None))
        pa, pb = PAPER_TABLE2[key]
        fmt = lambda v: "--" if v is None else f"{v:.2f}"   # noqa: E731
        lines.append(f"| {key} | {metric} | {fmt(a)} | {fmt(b)} | {pa} | {pb} |")
    lines += ["", "Generated by `scripts/run_downstream.py`."]

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"\nreport -> {path}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit", type=int, default=None,
                    help="use at most N samples per arm")
    ap.add_argument("--epochs", type=int, default=None,
                    help="override the epoch count for all three tasks")
    ap.add_argument("--rebuild-realised", action="store_true",
                    help="regenerate the realised arm from scratch")
    ap.add_argument("--tasks", nargs="*", default=["segmentation", "authenticity", "ocr"],
                    choices=["segmentation", "authenticity", "ocr"])
    ap.add_argument("--set", action="append", default=[],
                    metavar="SECTION.KEY=VALUE")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.set:
        override(cfg, args.set)
    if args.epochs is not None:
        for key in ("segmentation", "authenticity", "ocr"):
            cfg["downstream"][key]["epochs"] = int(args.epochs)

    device = torch.device(args.device or
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[downstream] device={device}")

    synth_dir = cfg["data"]["synthetic_seals"]
    realised_dir = cfg["data"]["realised_dir"]
    real_dir = cfg["data"]["real_dir"]

    arm_a = scan_arm(synth_dir, args.limit)

    need = [it for it in arm_a if os.path.isfile(it["mask"])]
    if len(need) < len(arm_a):
        print(f"[downstream] warning: {len(arm_a) - len(need)} samples have no mask")

    # ---- build arm B ----------------------------------------------------
    from seal2real.downstream.realise import DatasetRealiser
    realiser = DatasetRealiser(cfg, device)
    realiser.realise_dir(synth_dir, realised_dir,
                         limit=args.limit, overwrite=args.rebuild_realised)
    arm_b = scan_arm(realised_dir, args.limit)

    n = min(len(arm_a), len(arm_b))
    arm_a, arm_b = arm_a[:n], arm_b[:n]
    train_idx, val_idx = split_indices(n, float(cfg["downstream"]["train_ratio"]))
    train_a = [arm_a[i] for i in train_idx]
    val_a = [arm_a[i] for i in val_idx]
    train_b = [arm_b[i] for i in train_idx]
    val_b = [arm_b[i] for i in val_idx]

    real_items = scan_images(real_dir, args.limit) if os.path.isdir(real_dir) else []
    if "authenticity" in args.tasks and not real_items:
        print("[downstream] warning: no real images, authenticity task skipped")
        args.tasks = [t for t in args.tasks if t != "authenticity"]

    charset = collect_charset(arm_a + arm_b + real_items)
    if not charset:
        print("[downstream] warning: no text labels, OCR task skipped")
        args.tasks = [t for t in args.tasks if t != "ocr"]

    results: dict[str, tuple] = {}
    for task, runner in (("segmentation", lambda items: run_segmentation(items[0], items[1], cfg, device)),
                         ("authenticity", lambda items: run_authenticity(items[0], items[1], real_items, cfg, device)),
                         ("ocr", lambda items: run_ocr(items[0], items[1], charset, cfg, device))):
        if task not in args.tasks:
            continue
        print(f"\n== {task} ==")
        print("  arm A (traditional)")
        a = runner((train_a, val_a))
        print("  arm B (Seal2Real)")
        b = runner((train_b, val_b))
        results[task] = (a, b)

    write_report(os.path.join(cfg["data"]["out_dir"], "table2_report.md"),
                 results, cfg, len(train_a))


if __name__ == "__main__":
    main()
