"""Downstream task 3 -- text recognition under seals (paper Table 2).

**Divergence, documented on purpose.**  The paper uses SwinTextSpotter [46].
Reproducing that model is out of scope here, so this module provides a
CRNN + CTC recogniser trained on the seal-text labels produced by the
synthesiser.  Numbers from this backend are therefore *not* comparable with
Table 2's 75.34 / 81.59; set ``downstream.ocr.backend: swin`` to get an
explicit ``NotImplementedError`` instead of a misleading number.
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

BLANK = 0          # CTC blank index


# ---------------------------------------------------------------------------
# text encoding
# ---------------------------------------------------------------------------

def build_charset(extra: str = "") -> str:
    """Index 0 is reserved for CTC blank, so the charset starts at index 1."""
    return extra


def encode_text(text: str, charset: str) -> torch.Tensor:
    """Map a string to CTC target indices (unknown characters are dropped)."""
    lookup = {ch: i + 1 for i, ch in enumerate(charset)}
    ids = [lookup[ch] for ch in text if ch in lookup]
    return torch.tensor(ids, dtype=torch.long)


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------

def _conv_bn(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1),
                         nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class CRNN(nn.Module):
    """CNN feature extractor + BiLSTM + CTC head.  Input ``[B,3,H,W]``."""

    def __init__(self, num_classes: int, hidden: int = 128):
        super().__init__()
        self.cnn = nn.Sequential(
            _conv_bn(3, 32), nn.MaxPool2d(2, 2),
            _conv_bn(32, 64), nn.MaxPool2d(2, 2),
            _conv_bn(64, 128), nn.MaxPool2d((2, 1), (2, 1)),
            _conv_bn(128, 128), nn.MaxPool2d((2, 1), (2, 1)),
            nn.AdaptiveAvgPool2d((1, None)),
        )
        self.rnn = nn.LSTM(128, hidden, num_layers=2, bidirectional=True,
                           batch_first=True)
        self.head = nn.Linear(hidden * 2, num_classes + 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.cnn(x)                       # [B, C, 1, T]
        feats = feats.squeeze(2).permute(0, 2, 1)  # [B, T, C]
        feats, _ = self.rnn(feats)
        return self.head(feats)                   # [B, T, num_classes+1]


# ---------------------------------------------------------------------------
# CTC helpers
# ---------------------------------------------------------------------------

def ctc_loss(logits: torch.Tensor, targets: Sequence[torch.Tensor]) -> torch.Tensor:
    """``logits`` [B,T,C]; ``targets`` list of 1-D index tensors."""
    log_probs = F.log_softmax(logits, dim=-1).permute(1, 0, 2)   # [T,B,C]
    lengths = torch.full((logits.shape[0],), logits.shape[1],
                         dtype=torch.long, device=logits.device)
    target_lengths = torch.tensor([max(1, len(t)) for t in targets],
                                  dtype=torch.long, device=logits.device)
    padded = torch.zeros(len(targets), int(target_lengths.max()),
                         dtype=torch.long, device=logits.device)
    for i, t in enumerate(targets):
        if len(t):
            padded[i, :len(t)] = t.to(logits.device)
    return F.ctc_loss(log_probs, padded, lengths, target_lengths,
                      blank=BLANK, zero_infinity=True)


@torch.no_grad()
def greedy_decode(logits: torch.Tensor, charset: str) -> list[str]:
    """Collapse repeats and blanks, then map indices back to characters."""
    best = logits.argmax(dim=-1)                  # [B, T]
    out: list[str] = []
    for row in best:
        chars, prev = [], BLANK
        for idx in row.tolist():
            if idx != prev and idx != BLANK:
                if 1 <= idx <= len(charset):
                    chars.append(charset[idx - 1])
            prev = idx
        out.append("".join(chars))
    return out


def char_accuracy(pred: Sequence[str], target: Sequence[str]) -> float:
    """1 - character error rate over the batch (clipped at 0)."""
    total_edits = total_chars = 0
    for p, t in zip(pred, target):
        total_edits += _edit_distance(p, t)
        total_chars += max(1, len(t))
    return max(0.0, 1.0 - total_edits / total_chars)


def sequence_accuracy(pred: Sequence[str], target: Sequence[str]) -> float:
    if not target:
        return 0.0
    return sum(p == t for p, t in zip(pred, target)) / len(target)


def _edit_distance(a: str, b: str) -> int:
    if not a:
        return len(b)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]
