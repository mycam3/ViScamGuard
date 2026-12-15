"""Train all models, evaluate them, and write reports/metrics.json + reports/results.md.

Usage:  python scripts/train_eval.py [--seeds 3]

Protocol
- Real train.csv is de-duplicated, then split 85/15 into train/val (seeded).
- Val is used for early stopping (PyTorch) and for choosing each model's
  decision threshold (max F1). Test sets are never used for any choice.
- Test sets: real test.csv (as released), real test with messages that also
  appear in train removed ("dedup"), and our 60 hand-written hard messages.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scamguard.baseline import TfidfLR  # noqa: E402
from scamguard.data import dedup, load_hard, load_real, load_synth, remove_overlap, train_val_split  # noqa: E402
from scamguard.metrics import best_f1_threshold, report  # noqa: E402
from scamguard.redflags import rule_score  # noqa: E402
from scamguard.torch_model import Config, TorchScamClassifier  # noqa: E402


def latency_ms(fn, texts, repeat=3) -> float:
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        for t in texts:
            fn([t])
        best = min(best, (time.perf_counter() - t0) / len(texts) * 1000)
    return round(best, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()

    raw_tr_t, raw_tr_y = load_real("train")
    tr_all_t, tr_all_y = dedup(raw_tr_t, raw_tr_y)
    (tr_t, tr_y), (va_t, va_y) = train_val_split(tr_all_t, tr_all_y, 0.15, seed=0)
    te_t, te_y = load_real("test")
    ted_t, ted_y = remove_overlap(te_t, te_y, raw_tr_t)
    hd_t, hd_y = load_hard()
    sy_t, sy_y = load_synth("train")

    tests = {"real_test": (te_t, te_y), "real_test_dedup": (ted_t, ted_y), "hard_handwritten": (hd_t, hd_y)}
    data_info = {
        "real_train_raw": len(raw_tr_t), "real_train_after_dedup": len(tr_all_t),
        "train": len(tr_t), "val": len(va_t), "real_test": len(te_t), "real_test_dedup": len(ted_t),
        "hard_handwritten": len(hd_t), "synthetic_train": len(sy_t),
        "train_pos_rate": round(sum(tr_y) / len(tr_y), 3),
    }
    print(json.dumps(data_info, indent=2))

    results: dict[str, dict] = {}

    def evaluate(name, score_fn, extra=None):
        thr = best_f1_threshold(va_y, score_fn(va_t))
        res = {"threshold": round(thr, 4), **(extra or {})}
        for tname, (tt, ty) in tests.items():
            res[tname] = report(ty, score_fn(tt), thr)
        res["latency_ms_per_msg"] = latency_ms(score_fn, te_t[:200])
        results[name] = res
        print(name, {k: res[k]["f1"] for k in tests}, "thr", res["threshold"])
        return res

    # 1) rule baseline
    evaluate("rules_redflags", lambda ts: np.array([rule_score(t) for t in ts]))

    # 2) TF-IDF + LR
    evaluate("tfidf_logreg", TfidfLR().fit(tr_t, tr_y).predict_proba)
    lr = TfidfLR().fit(tr_t + sy_t, tr_y + sy_y)
    evaluate("tfidf_logreg_plus_synth", lr.predict_proba)

    # 3) PyTorch fastText, several seeds -> mean/std; keep seed 0 as the shipped model
    def torch_runs(name, train_t, train_y, seeds):
        per_seed = []
        models = []
        for s in range(seeds):
            m = TorchScamClassifier(Config(seed=s)).fit(train_t, train_y, va_t, va_y)
            models.append(m)
            evaluate(f"{name}_seed{s}", m.predict_proba, {"epochs_run": len(m.history)})
            per_seed.append(results.pop(f"{name}_seed{s}"))
        agg = {"seeds": seeds, "threshold": per_seed[0]["threshold"], "latency_ms_per_msg": per_seed[0]["latency_ms_per_msg"]}
        for tname in tests:
            agg[tname] = {}
            for k in ("precision", "recall", "f1", "fpr", "pr_auc", "roc_auc", "accuracy"):
                vals = [r[tname].get(k) for r in per_seed if r[tname].get(k) is not None]
                if vals:
                    agg[tname][k] = round(statistics.mean(vals), 4)
                    agg[tname][k + "_std"] = round(statistics.pstdev(vals), 4)
            agg[tname]["n"] = per_seed[0][tname]["n"]
        results[name] = agg
        print(name, {k: agg[k]["f1"] for k in tests})
        return models[0]

    torch_runs("torch_fasttext", tr_t, tr_y, args.seeds)
    ft = torch_runs("torch_fasttext_plus_synth", tr_t + sy_t, tr_y + sy_y, args.seeds)
    torch_runs("torch_fasttext_synth_only", sy_t, sy_y, args.seeds)

    # 4) Ensemble: average of LR and PyTorch probabilities (both trained on real + synthetic)
    evaluate("ensemble_lr_torch", lambda ts: (lr.predict_proba(ts) + ft.predict_proba(ts)) / 2)

    # save shipped models (trained on train split; threshold from val)
    mdir = ROOT / "models"
    mdir.mkdir(exist_ok=True)
    lr.save(mdir / "tfidf_logreg.pkl")
    ft.save(mdir / "torch_fasttext")
    (mdir / "thresholds.json").write_text(json.dumps({
        "tfidf_logreg": results["tfidf_logreg_plus_synth"]["threshold"],
        "torch_fasttext": results["torch_fasttext_plus_synth"]["threshold"],
        "ensemble_lr_torch": results["ensemble_lr_torch"]["threshold"],
    }, indent=2))
    (mdir / "torch_fasttext" / "history.json").write_text(json.dumps(ft.history, indent=2))

    out = {"data": data_info, "results": results}
    rep = ROOT / "reports"
    rep.mkdir(exist_ok=True)
    (rep / "metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    (rep / "results.md").write_text(to_markdown(out, list(tests)))
    print("wrote reports/metrics.json and reports/results.md")


def to_markdown(out: dict, test_names: list[str]) -> str:
    lines = ["# Results", "", "Generated by `python scripts/train_eval.py`. Threshold chosen on validation (max F1).", ""]
    lines += ["## Data", "", "| item | count |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in out["data"].items()]
    for tname in test_names:
        lines += ["", f"## {tname}", "", "| model | precision | recall | F1 | FPR | PR-AUC |", "|---|---|---|---|---|---|"]
        for model, r in out["results"].items():
            m = r[tname]
            fmt = lambda k: (f"{m[k]:.3f}" + (f" ± {m[k + '_std']:.3f}" if k + "_std" in m else "")) if k in m else "-"
            lines.append(f"| {model} | {fmt('precision')} | {fmt('recall')} | {fmt('f1')} | {fmt('fpr')} | {fmt('pr_auc')} |")
    lines += ["", "## Latency (CPU, ms per message, batch size 1)", "", "| model | ms |", "|---|---|"]
    lines += [f"| {m} | {r['latency_ms_per_msg']} |" for m, r in out["results"].items()]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
