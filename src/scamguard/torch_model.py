"""PyTorch model: fastText-style classifier with hashed n-gram embeddings.

Why this architecture?
- SMS are short and noisy (no diacritics, teencode, typos). Character n-grams
  are robust to that; word bigrams capture phrases like "chuyen khoan".
- Hashing avoids storing a vocabulary and handles unseen words gracefully.
- It trains in seconds on CPU and serves in well under 1 ms per message,
  which matters for a high-traffic product.

Pipeline: text -> normalize -> ids of hashed (word unigrams, word bigrams,
char 3-5 grams) -> nn.EmbeddingBag(mean) -> MLP -> logit.
"""
from __future__ import annotations

import json
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .text import normalize


@dataclass
class Config:
    n_buckets: int = 2 ** 17
    # defaults chosen by scripts/tune_torch.py (validation PR-AUC)
    dim: int = 32
    hidden: int = 32
    dropout: float = 0.1
    char_min: int = 3
    char_max: int = 4
    lr: float = 3e-3
    weight_decay: float = 1e-4
    epochs: int = 30
    batch_size: int = 64
    patience: int = 5
    seed: int = 0


def _hash(s: str, n: int) -> int:
    # zlib.crc32 is stable across processes (Python's hash() is salted)
    return zlib.crc32(s.encode("utf-8")) % n


def featurize(text: str, cfg: Config) -> list[int]:
    toks = normalize(text).split()
    feats = [f"w:{t}" for t in toks]
    feats += [f"b:{a}_{b}" for a, b in zip(toks, toks[1:])]
    for t in toks:
        w = f"<{t}>"
        for n in range(cfg.char_min, cfg.char_max + 1):
            feats += [f"c:{w[i:i + n]}" for i in range(max(1, len(w) - n + 1))]
    if not feats:
        feats = ["<empty>"]
    return [_hash(f, cfg.n_buckets) for f in feats]


class FastTextClassifier(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.emb = nn.EmbeddingBag(cfg.n_buckets, cfg.dim, mode="mean")
        self.mlp = nn.Sequential(
            nn.Dropout(cfg.dropout), nn.Linear(cfg.dim, cfg.hidden), nn.ReLU(),
            nn.Dropout(cfg.dropout), nn.Linear(cfg.hidden, 1),
        )
        nn.init.uniform_(self.emb.weight, -0.05, 0.05)

    def forward(self, ids: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.emb(ids, offsets)).squeeze(-1)


def _batch(feat_lists: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    offsets = torch.tensor([0] + [len(f) for f in feat_lists[:-1]]).cumsum(0)
    ids = torch.tensor([i for f in feat_lists for i in f], dtype=torch.long)
    return ids, offsets


class TorchScamClassifier:
    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or Config()
        torch.manual_seed(self.cfg.seed)
        self.model = FastTextClassifier(self.cfg)
        self.history: list[dict] = []

    def fit(self, texts, labels, val_texts=None, val_labels=None, verbose=False) -> "TorchScamClassifier":
        from sklearn.metrics import average_precision_score

        cfg = self.cfg
        g = torch.Generator().manual_seed(cfg.seed)
        X = [featurize(t, cfg) for t in texts]
        y = torch.tensor(labels, dtype=torch.float32)
        pos = float(y.sum())
        pos_weight = torch.tensor((len(y) - pos) / max(pos, 1.0))  # handle class imbalance
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

        best, best_state, bad = -1.0, None, 0
        for epoch in range(cfg.epochs):
            self.model.train()
            perm = torch.randperm(len(X), generator=g).tolist()
            total = 0.0
            for i in range(0, len(perm), cfg.batch_size):
                idx = perm[i:i + cfg.batch_size]
                ids, off = _batch([X[j] for j in idx])
                loss = loss_fn(self.model(ids, off), y[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
            rec = {"epoch": epoch + 1, "train_loss": round(total / len(X), 4)}
            if val_texts is not None:
                ap = float(average_precision_score(val_labels, self.predict_proba(val_texts)))
                rec["val_pr_auc"] = round(ap, 4)
                if ap > best + 1e-4:
                    best, bad = ap, 0
                    best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
                else:
                    bad += 1
            self.history.append(rec)
            if verbose:
                print(rec)
            if val_texts is not None and bad >= cfg.patience:  # early stopping
                break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def predict_proba(self, texts: list[str]) -> np.ndarray:
        self.model.eval()
        out = []
        for i in range(0, len(texts), 256):
            ids, off = _batch([featurize(t, self.cfg) for t in texts[i:i + 256]])
            out.append(torch.sigmoid(self.model(ids, off)).numpy())
        return np.concatenate(out) if out else np.zeros(0)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path / "model.pt")
        (path / "config.json").write_text(json.dumps(asdict(self.cfg), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "TorchScamClassifier":
        path = Path(path)
        obj = cls(Config(**json.loads((path / "config.json").read_text())))
        obj.model.load_state_dict(torch.load(path / "model.pt", map_location="cpu", weights_only=True))
        obj.model.eval()
        return obj
