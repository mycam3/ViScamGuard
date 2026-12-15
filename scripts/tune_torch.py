"""Small hyper-parameter sweep for the PyTorch model, scored on the VALIDATION split only.

Usage: python scripts/tune_torch.py
Writes reports/tuning.json. Pick the best config and set it as the default in Config.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sklearn.metrics import average_precision_score, f1_score  # noqa: E402

from scamguard.data import dedup, load_real, train_val_split  # noqa: E402
from scamguard.metrics import best_f1_threshold  # noqa: E402
from scamguard.torch_model import Config, TorchScamClassifier  # noqa: E402

GRID = {
    "dim": [32, 64, 128],
    "dropout": [0.1, 0.3, 0.5],
    "lr": [1e-3, 3e-3],
    "char_max": [4, 5],
}


def main():
    t, y = dedup(*load_real("train"))
    (tr_t, tr_y), (va_t, va_y) = train_val_split(t, y, 0.15, seed=0)
    rows = []
    for vals in itertools.product(*GRID.values()):
        params = dict(zip(GRID, vals))
        m = TorchScamClassifier(Config(**params, hidden=params["dim"])).fit(tr_t, tr_y, va_t, va_y)
        s = m.predict_proba(va_t)
        thr = best_f1_threshold(va_y, s)
        row = {**params, "val_pr_auc": round(float(average_precision_score(va_y, s)), 4),
               "val_f1": round(float(f1_score(va_y, s >= thr)), 4), "epochs": len(m.history)}
        rows.append(row)
        print(row, flush=True)
    rows.sort(key=lambda r: (-r["val_pr_auc"], -r["val_f1"]))
    (ROOT / "reports" / "tuning.json").write_text(json.dumps(rows, indent=2))
    print("best:", rows[0])


if __name__ == "__main__":
    main()
