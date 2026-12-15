"""CLI:  python scripts/predict.py "nội dung tin nhắn" [--llm]"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scamguard.pipeline import ScamGuard  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    ap.add_argument("--llm", action="store_true", help="explain with Claude (needs credentials)")
    args = ap.parse_args()
    print(json.dumps(ScamGuard().analyze(args.text, use_llm=args.llm).to_dict(), ensure_ascii=False, indent=2))
