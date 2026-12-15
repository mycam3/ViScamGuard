"""Dataset loading.

- real:  Vietnamese SMS Dataset with Quality Assurance (CC BY 4.0), see data/real/SOURCE.md
- synth: our template-based synthetic scam/legit messages (augmentation experiment)
- hard:  60 hand-written messages with new scam patterns and tricky legit messages
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def _key(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def load_real(split: str) -> tuple[list[str], list[int]]:
    with open(DATA_DIR / "real" / f"{split}.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    return [r["message"] for r in rows], [int(r["label"]) for r in rows]


def dedup(texts: list[str], labels: list[int]) -> tuple[list[str], list[int]]:
    seen, out_t, out_y = set(), [], []
    for t, y in zip(texts, labels):
        k = _key(t)
        if k not in seen:
            seen.add(k)
            out_t.append(t)
            out_y.append(y)
    return out_t, out_y


def remove_overlap(test_t: list[str], test_y: list[int], train_t: list[str]) -> tuple[list[str], list[int]]:
    """Drop test messages that also appear (after light normalisation) in train."""
    seen = {_key(t) for t in train_t}
    kept = [(t, y) for t, y in zip(test_t, test_y) if _key(t) not in seen]
    return [t for t, _ in kept], [y for _, y in kept]


def load_hard() -> tuple[list[str], list[int]]:
    rows = [json.loads(line) for line in open(DATA_DIR / "hard_test.jsonl", encoding="utf-8") if line.strip()]
    return [r["text"] for r in rows], [r["label"] for r in rows]


def load_synth(split: str, seed: int = 42) -> tuple[list[str], list[int]]:
    from .synth import generate

    samples = [s for s in generate(seed=seed) if s.split == split or (split == "train" and s.split == "val")]
    return [s.text for s in samples], [s.label for s in samples]


def train_val_split(texts, labels, val_frac=0.15, seed=0):
    import random

    idx = list(range(len(texts)))
    random.Random(seed).shuffle(idx)
    n_val = int(len(idx) * val_frac)
    val, tr = idx[:n_val], idx[n_val:]
    pick = lambda ids: ([texts[i] for i in ids], [labels[i] for i in ids])
    return pick(tr), pick(val)
