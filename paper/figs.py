import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

D = json.load(open(str(__import__("pathlib").Path(__file__).resolve().parent/"fig_data.json")))
M = json.load(open(str(__import__("pathlib").Path(__file__).resolve().parents[1]) + "/reports/metrics.json"))["results"]
T = json.load(open(str(__import__("pathlib").Path(__file__).resolve().parents[1]) + "/reports/transformer_results.json"))["results"]
OUT = str(__import__("pathlib").Path(__file__).resolve().parent/"figs") + "/"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7, "figure.dpi": 200})
BLUE, RED, GREY, AMB, TEAL, PURP = "#1240e0", "#d11a2a", "#8a90a0", "#e08a00", "#138a8a", "#7a3fbf"
W1 = 3.4  # IEEE column width (in)

# Fig 1: pipeline
fig, ax = plt.subplots(figsize=(9.5, 2.3)); ax.set_xlim(0, 100); ax.set_ylim(0, 30); ax.axis("off")
def box(x, y, w, h, txt, c, fc="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", ec=c, fc=fc, lw=1.2))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=7)
def arr(x1, y1, x2, y2):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color="#333", lw=0.9))
box(0, 11, 10, 8, "SMS text", "#333")
box(14, 9, 17, 12, "normalize()\nstrip diacritics, teencode,\nmask URL/phone/money", BLUE, "#eef2ff")
box(36, 21.5, 24, 6.5, "TF-IDF (word 1-2, char 2-5)\n+ Logistic Regression", BLUE)
box(36, 11.5, 24, 6.5, "hashed n-grams → EmbeddingBag\n→ MLP (PyTorch)", BLUE)
box(36, 1.5, 24, 6.5, "15 red-flag rules", AMB)
box(65, 15.5, 12, 8, "mean prob.\n→ threshold", BLUE)
box(81, 15.5, 18, 8, "risk level\nsafe / suspicious / scam", RED, "#fdecee")
box(65, 1, 34, 8, "explanation: rule reasons + top LR terms\noptional Claude (JSON schema) → advice", AMB, "#fff6e6")
arr(10, 15, 14, 15); arr(31, 17, 36, 24.5); arr(31, 15, 36, 14.8); arr(31, 13, 36, 5)
arr(60, 24.5, 65, 21); arr(60, 14.8, 65, 18); arr(77, 19.5, 81, 19.5); arr(60, 4.8, 65, 5)
fig.savefig(OUT + "pipeline.pdf", bbox_inches="tight"); plt.close(fig)

# Fig 2: data
c = D["counts"]
fig, axs = plt.subplots(1, 2, figsize=(W1 * 2.05, 1.9))
ax = axs[0]
cats = ["train (raw)", "train (dedup)", "val", "test", "test (dedup)", "synthetic", "hand-written"]
vals = [2394, 2031 - 304, 304, 597, 546, 2065, 60]
vals[1] = 1727
ax.barh(cats[::-1], vals[::-1], color=[GREY, GREY, BLUE, BLUE, BLUE, GREY, GREY][::-1])
for i, v in enumerate(vals[::-1]): ax.text(v + 30, i, str(v), va="center", fontsize=6.5)
ax.set_xlabel("messages"); ax.set_title("(a) data splits"); ax.set_xlim(0, 2900)
ax = axs[1]
import numpy as np
bins = np.linspace(0, 400, 41)
ax.hist([min(x, 399) for x in D["len"]["neg"]], bins=bins, alpha=.7, color=BLUE, label=f"legit (n={c['train_neg']})")
ax.hist([min(x, 399) for x in D["len"]["pos"]], bins=bins, alpha=.7, color=RED, label=f"spam/scam (n={c['train_pos']})")
ax.set_xlabel("characters per message (train, clipped at 400)"); ax.set_ylabel("count"); ax.legend(frameon=False)
ax.set_title("(b) message length by class")
fig.tight_layout(); fig.savefig(OUT + "data.pdf", bbox_inches="tight"); plt.close(fig)

# Fig 3: model comparison grouped bars
rows = [("Rules", "rules_redflags"), ("LR real", "tfidf_logreg"), ("LR real+syn", "tfidf_logreg_plus_synth"),
        ("fastText real", "torch_fasttext"), ("fastText real+syn", "torch_fasttext_plus_synth"),
        ("fastText syn only", "torch_fasttext_synth_only"), ("Ensemble", "ensemble_lr_torch")]
trows = [("XLM-R", "FacebookAI/xlm-roberta-base"), ("ViSoBERT", "uitnlp/visobert")]
labels = [r[0] for r in rows] + [r[0] for r in trows]
def get(src, k, t): return src[k][t]["f1"], src[k][t].get("f1_std", 0)
real = [get(M, k, "real_test_dedup") for _, k in rows] + [get(T, k, "real_test_dedup") for _, k in trows]
hard = [get(M, k, "hard_handwritten") for _, k in rows] + [get(T, k, "hard_handwritten") for _, k in trows]
x = np.arange(len(labels)); w = .38
fig, ax = plt.subplots(figsize=(W1 * 2.05, 2.1))
ax.bar(x - w / 2, [v for v, _ in real], w, yerr=[s for _, s in real], color=BLUE, label="real test (dedup, n=546)", capsize=2)
ax.bar(x + w / 2, [v for v, _ in hard], w, yerr=[s for _, s in hard], color=AMB, label="hand-written hard set (n=60)", capsize=2)
for i, (v, sd) in enumerate(real): ax.text(i - w / 2, v + sd + .015, f"{v:.2f}", ha="center", fontsize=5.3)
for i, (v, sd) in enumerate(hard): ax.text(i + w / 2, v + sd + .015, f"{v:.2f}", ha="center", fontsize=5.3)
ax.set_xticks(x, labels, rotation=20, ha="right"); ax.set_ylim(0, 1.0); ax.set_ylabel("F1")
ax.axvline(len(rows) - .5, color="#ccc", lw=.8, ls="--")
ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(); fig.savefig(OUT + "comparison.pdf", bbox_inches="tight"); plt.close(fig)

# Fig 4: PR curves
fig, ax = plt.subplots(figsize=(W1, 2.4))
cols = {"Rules": GREY, "TF-IDF+LR (real)": TEAL, "TF-IDF+LR (real+synth)": BLUE, "PyTorch fastText (real+synth)": PURP, "Ensemble": RED}
for k, v in D["curves"].items():
    ax.plot(v["r"], v["p"], color=cols[k], lw=1.1, label=f"{k} (AP {v['ap']:.3f})")
ax.set_xlabel("recall"); ax.set_ylabel("precision"); ax.set_xlim(0, 1.01); ax.set_ylim(0, 1.02)
ax.legend(frameon=False, loc="lower left", fontsize=6)
fig.tight_layout(); fig.savefig(OUT + "pr_curves.pdf", bbox_inches="tight"); plt.close(fig)

# Fig 5: F1 vs latency
pts = [("Rules", M["rules_redflags"]["latency_ms_per_msg"], M["rules_redflags"]["real_test_dedup"]["f1"], GREY),
       ("TF-IDF+LR", M["tfidf_logreg"]["latency_ms_per_msg"], M["tfidf_logreg"]["real_test_dedup"]["f1"], BLUE),
       ("fastText", M["torch_fasttext_plus_synth"]["latency_ms_per_msg"], M["torch_fasttext_plus_synth"]["real_test_dedup"]["f1"], PURP),
       ("Ensemble", M["ensemble_lr_torch"]["latency_ms_per_msg"], M["ensemble_lr_torch"]["real_test_dedup"]["f1"], RED),
       ("XLM-R (CPU)", T["FacebookAI/xlm-roberta-base"]["latency_ms_cpu"], T["FacebookAI/xlm-roberta-base"]["real_test_dedup"]["f1"], TEAL),
       ("ViSoBERT (CPU)", T["uitnlp/visobert"]["latency_ms_cpu"], T["uitnlp/visobert"]["real_test_dedup"]["f1"], AMB)]
fig, ax = plt.subplots(figsize=(W1, 2.2))
for n, l, f, col in pts:
    ax.scatter(l, f, color=col, s=28, zorder=3); ax.annotate(n, (l, f), xytext=((4, -10) if n in ("Ensemble", "fastText", "ViSoBERT (CPU)") else (4, 4)), textcoords="offset points", fontsize=6.5)
ax.set_xscale("log"); ax.set_xlabel("CPU latency per message, batch 1 (ms, log)"); ax.set_ylabel("F1 (real test, dedup)")
ax.set_ylim(0.5, 0.93); ax.set_xlim(0.05, 600)
fig.tight_layout(); fig.savefig(OUT + "latency.pdf", bbox_inches="tight"); plt.close(fig)

# Fig 6: confusion matrix + Fig 7 features
fig, ax = plt.subplots(figsize=(2.3, 1.9))
cm = np.array(D["cm"]); ax.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2): ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > 200 else "black", fontsize=9)
ax.set_xticks([0, 1], ["legit", "spam/\nscam"]); ax.set_yticks([0, 1], ["legit", "spam/scam"]); ax.set_xlabel("predicted"); ax.set_ylabel("true")
for s in ax.spines.values(): s.set_visible(False)
fig.tight_layout(); fig.savefig(OUT + "confusion.pdf", bbox_inches="tight"); plt.close(fig)

fig, ax = plt.subplots(figsize=(W1, 2.6))
feats = D["top_neg"][:10][::-1] + D["top_pos"][-10:]
feats = sorted(D["top_neg"][:10] + D["top_pos"][-10:], key=lambda t: t[1])
ax.barh([f[0] for f in feats], [f[1] for f in feats], color=[RED if f[1] > 0 else BLUE for f in feats])
ax.axvline(0, color="#333", lw=.6); ax.set_xlabel("LR coefficient (word features)"); ax.tick_params(axis="y", labelsize=6.5)
fig.tight_layout(); fig.savefig(OUT + "features.pdf", bbox_inches="tight"); plt.close(fig)

# Fig 8: learning curves
fig, ax = plt.subplots(figsize=(W1, 2.0))
for k, col, lab in [("uitnlp/visobert", AMB, "ViSoBERT"), ("FacebookAI/xlm-roberta-base", TEAL, "XLM-R")]:
    h = T[k]["history_seed0"]; ax.plot([e["epoch"] for e in h], [e["val_pr_auc"] for e in h], "o-", color=col, ms=3, lw=1, label=f"{lab} val")
    ax.axhline(T[k]["real_test_dedup"]["pr_auc"], color=col, ls=":", lw=1, label=f"{lab} test (dedup)")
hist = json.load(open(str(__import__("pathlib").Path(__file__).resolve().parents[1]) + "/models/torch_fasttext/history.json"))
ax.plot([e["epoch"] for e in hist], [e["val_pr_auc"] for e in hist], "o-", color=PURP, ms=3, lw=1, label="fastText val")
ax.axhline(M["torch_fasttext_plus_synth"]["real_test_dedup"]["pr_auc"], color=PURP, ls=":", lw=1, label="fastText test (dedup)")
ax.set_xlabel("epoch"); ax.set_ylabel("PR-AUC"); ax.set_ylim(0.70, 1.0); ax.legend(frameon=False, fontsize=5.5, ncol=2, loc="lower center")
fig.tight_layout(); fig.savefig(OUT + "curves.pdf", bbox_inches="tight"); plt.close(fig)
print("figs done")
