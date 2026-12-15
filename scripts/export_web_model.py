"""Export the TF-IDF + LR model to web/model.json for the in-browser demo (web/index.html).

Usage: python scripts/export_web_model.py   (after scripts/train_eval.py)
Parity with Python is checked by: node web/check_parity.js  (see that file)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scamguard.baseline import TfidfLR  # noqa: E402

lr = TfidfLR.load(ROOT / "models" / "tfidf_logreg.pkl")
feats, clf = lr.pipe.named_steps["feats"], lr.pipe.named_steps["clf"]
coef, off = clf.coef_[0], 0
out = {"intercept": round(float(clf.intercept_[0]), 6)}
for name, vec in feats.transformer_list:
    out[name] = {t: [round(float(vec.idf_[i]), 4), round(float(coef[off + i]), 5)] for t, i in vec.vocabulary_.items()}
    off += len(vec.vocabulary_)
out["threshold"] = json.loads((ROOT / "models" / "thresholds.json").read_text())["tfidf_logreg"]
(ROOT / "web" / "model.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
print("wrote web/model.json")
