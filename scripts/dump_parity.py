"""Write /tmp/parity.json (texts, normalized form, Python probabilities) for web/check_parity.js."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scamguard.baseline import TfidfLR  # noqa: E402
from scamguard.data import load_hard, load_real  # noqa: E402
from scamguard.redflags import find_flags  # noqa: E402
from scamguard.text import normalize  # noqa: E402

lr = TfidfLR.load(Path(__file__).resolve().parents[1] / "models" / "tfidf_logreg.pkl")
texts = load_real("test")[0] + load_hard()[0]
rows = [{"t": t, "n": normalize(t), "p": float(p), "f": len(find_flags(t))} for t, p in zip(texts, lr.predict_proba(texts))]
json.dump(rows, open("/tmp/parity.json", "w"), ensure_ascii=False)
print(len(rows), "rows -> /tmp/parity.json")
