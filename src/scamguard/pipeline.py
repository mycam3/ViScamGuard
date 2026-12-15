"""End-to-end inference: score -> risk level -> explanation."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import llm
from .baseline import TfidfLR
from .redflags import find_flags
from .torch_model import TorchScamClassifier

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


@dataclass
class Analysis:
    text: str
    score: float
    risk: str  # "an_toan" | "dang_ngo" | "lua_dao"
    threshold: float
    model_scores: dict
    red_flags: list[str]
    top_terms: list[tuple[str, float]]
    llm: dict | None = field(default=None)

    def to_dict(self) -> dict:
        return asdict(self)


class ScamGuard:
    """Ensemble of TF-IDF+LR and the PyTorch model (probabilities averaged)."""

    def __init__(self, models_dir: str | Path = MODELS_DIR):
        models_dir = Path(models_dir)
        if not (models_dir / "thresholds.json").exists():
            raise FileNotFoundError(f"No trained models in {models_dir}. Run: python scripts/train_eval.py")
        self.lr = TfidfLR.load(models_dir / "tfidf_logreg.pkl")
        self.ft = TorchScamClassifier.load(models_dir / "torch_fasttext")
        self.threshold = json.loads((models_dir / "thresholds.json").read_text())["ensemble_lr_torch"]
        # "suspicious" band: between 60% of the threshold and the threshold
        self.low = round(self.threshold * 0.6, 4)

    def scores(self, texts: list[str]):
        p_lr = self.lr.predict_proba(texts)
        p_ft = self.ft.predict_proba(texts)
        return (p_lr + p_ft) / 2, p_lr, p_ft

    def risk_of(self, score: float) -> str:
        if score >= self.threshold:
            return "lua_dao"
        if score >= self.low:
            return "dang_ngo"
        return "an_toan"

    def analyze(self, text: str, use_llm: bool = False) -> Analysis:
        s, p_lr, p_ft = self.scores([text])
        score = float(s[0])
        flags = [f.reason for f in find_flags(text)]
        a = Analysis(
            text=text, score=round(score, 4), risk=self.risk_of(score), threshold=self.threshold,
            model_scores={"tfidf_logreg": round(float(p_lr[0]), 4), "torch_fasttext": round(float(p_ft[0]), 4)},
            red_flags=flags, top_terms=self.lr.top_terms(text, k=5),
        )
        if use_llm:
            a.llm = llm.explain(text, score, flags)
        return a
