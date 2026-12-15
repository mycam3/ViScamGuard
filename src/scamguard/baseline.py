"""Classical baseline: TF-IDF (word 1-2 grams + char 2-5 grams) + Logistic Regression."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from .text import normalize


def build() -> Pipeline:
    feats = FeatureUnion([
        ("word", TfidfVectorizer(preprocessor=normalize, ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("char", TfidfVectorizer(preprocessor=normalize, analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                                 sublinear_tf=True, max_features=50_000)),
    ])
    try:  # scikit-learn >= 1.10 renamed C to alpha (alpha = 1 / C)
        clf = LogisticRegression(alpha=0.25, max_iter=2000, class_weight="balanced")
    except TypeError:
        clf = LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced")
    return Pipeline([("feats", feats), ("clf", clf)])


class TfidfLR:
    def __init__(self, pipe: Pipeline | None = None):
        self.pipe = pipe or build()

    def fit(self, texts: list[str], labels: list[int]) -> "TfidfLR":
        self.pipe.fit(texts, labels)
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return self.pipe.predict_proba(texts)[:, 1]

    def top_terms(self, text: str, k: int = 5) -> list[tuple[str, float]]:
        """Word n-grams in `text` that push the score towards 'scam' the most (coef * tfidf)."""
        feats: FeatureUnion = self.pipe.named_steps["feats"]
        coef = self.pipe.named_steps["clf"].coef_[0]
        x = feats.transform([text]).tocoo()
        names = feats.get_feature_names_out()
        contrib = sorted(((names[j], coef[j] * v) for j, v in zip(x.col, x.data) if names[j].startswith("word__")),
                         key=lambda t: -t[1])
        return [(n.split("__", 1)[1], round(float(c), 3)) for n, c in contrib[:k] if c > 0]

    def save(self, path: str | Path) -> None:
        with open(path, "wb") as f:
            pickle.dump(self.pipe, f)

    @classmethod
    def load(cls, path: str | Path) -> "TfidfLR":
        with open(path, "rb") as f:
            return cls(pickle.load(f))
