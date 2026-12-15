# 🛡️ ViScamGuard: Vietnamese scam SMS detection

**Live demo:** https://mycam3.github.io/ViScamGuard/ (runs in your browser, no data leaves the page)

Detects scam and spam SMS in Vietnamese, explains *why* a message is risky, and gives safety advice.
It is built for the setting of an e-wallet or banking app, where users regularly receive fake "bank staff
asking for OTP", fake prizes, "easy job" tasks and fake police messages.

- **ML core (measurable):** TF-IDF + Logistic Regression and a **PyTorch** fastText-style model, combined
  in an ensemble. Thresholds are tuned on validation data only.
- **GenAI layer (optional):** Claude turns the score and red flags into a short Vietnamese explanation with
  advice, using structured JSON output. Without an API key, the app falls back to a rule-based explanation.
- **Honest evaluation:** real data with a de-duplicated test set, a hand-written hard set, 3-seed mean ± std,
  and ablations on synthetic data augmentation.

📄 **Paper (PDF):** [paper/ViScamGuard_paper.pdf](paper/ViScamGuard_paper.pdf)

## Headline results

The shipped model is the ensemble (TF-IDF+LR and PyTorch, both trained on real + synthetic data).
Its threshold was chosen on validation.

| test set | n | precision | recall | F1 | false-positive rate | PR-AUC |
|---|---|---|---|---|---|---|
| Real SMS test (as released) | 597 | 0.842 | **0.975** | **0.903** | 6.6% | 0.944 |
| Real SMS test, train duplicates removed | 546 | 0.797 | 0.966 | 0.874 | 6.8% | 0.919 |
| Hand-written hard set (new scam patterns) | 60 | 0.829 | 0.967 | 0.892 | 20.0% | 0.969 |

Latency is about 2.4 ms per message on CPU for the ensemble, and about 0.35 ms for the PyTorch model alone.
All numbers come from `python scripts/train_eval.py` → [`reports/results.md`](reports/results.md).

### Ablations (F1, real test with duplicates removed / hard set)

| model | real (dedup) | hard set | note |
|---|---|---|---|
| Rule baseline (15 red-flag regexes) | 0.552 | 0.897 | high recall on hard set; 26% FPR on real data |
| TF-IDF + LR, real data only | **0.889** | 0.793 | best on real data, but weak on unseen patterns |
| TF-IDF + LR, real + synthetic | 0.879 | **0.918** | −1 pt on real, +12.5 pts on hard set |
| PyTorch, real data only | 0.818 ± 0.001 | 0.765 ± 0.013 | |
| PyTorch, real + synthetic | 0.852 ± 0.005 | 0.872 ± 0.007 | synthetic data helps the neural model on both sets |
| PyTorch, synthetic only | 0.544 ± 0.006 | 0.884 ± 0.002 | **domain gap**: synthetic data alone does not transfer to real SMS |
| **Ensemble (shipped)** | 0.874 | 0.892 | the best balance across both sets |

**Takeaways**

1. A simple, well-regularised linear model is a very strong baseline for short-text classification.
   The neural model only becomes competitive after data augmentation.
2. Synthetic data is useful as *augmentation*, but training on it alone fails on real messages (F1 0.54).
   Real data has formats such as carrier ads and bank notifications that templates don't cover.
3. 51 of the 597 released test messages also appear in the training set. Removing them lowers F1 by about
   3 points, which shows how small leaks inflate reported numbers.

> ⚠️ **Caveat about the hard set:** the 60 hand-written messages and the synthetic templates were written by
> the same author. Gains on the hard set are therefore partly optimistic. The real test set is the main metric.

## How it works

```
SMS text
  │
  ▼
normalize()  lowercase · strip diacritics · expand teencode (ko→khong, ck→chuyen khoan)
             mask entities: URLs (short / suspicious TLD / .vn), phone, money, numbers
  │
  ├──► TF-IDF (word 1–2 grams + char 2–5 grams) ─► Logistic Regression ─┐
  │                                                                     ├─► mean prob ─► threshold ─► risk level
  ├──► hashed n-grams ─► nn.EmbeddingBag ─► MLP (PyTorch) ──────────────┘   (an_toan / dang_ngo / lua_dao)
  │
  └──► red-flag rules (asks for OTP, fee to claim prize, "safe account", urgency, ...) ─► reasons
                                                                │
                                         optional: Claude (structured JSON) ─► explanation + advice
```

- **Text normalisation** ([`text.py`](src/scamguard/text.py)): Vietnamese SMS are often typed without
  diacritics, so both forms map to the same tokens. Entities are masked so the model learns patterns
  ("contains a shortened link") instead of specific values.
- **PyTorch model** ([`torch_model.py`](src/scamguard/torch_model.py)): word unigrams, bigrams and
  character 3–4 grams are hashed into 131k buckets and fed to `nn.EmbeddingBag` (mean), then an MLP.
  Training uses BCE with `pos_weight` for class imbalance, AdamW, and early stopping on validation PR-AUC.
  Hyper-parameters were chosen by a grid search on validation ([`scripts/tune_torch.py`](scripts/tune_torch.py)).
- **LLM explainer** ([`llm.py`](src/scamguard/llm.py)): the classifier decides; the LLM only explains.
  The SMS is passed inside `<tin_nhan>` tags as data (a prompt-injection guard), and the output is constrained
  by a JSON schema and validated. On refusal, timeout or bad output, it returns `None` and the UI shows the
  rule-based reasons instead.

## Data

| source | size | use |
|---|---|---|
| [Vietnamese SMS Dataset with Quality Assurance](https://github.com/HaiNam25023332/vietnamese_sms_dataset) (CC BY 4.0), real SMS, label 1 = spam/scam | 2,394 train / 597 test | main train + test |
| Synthetic, template-based ([`synth.py`](src/scamguard/synth.py)): 10 scam types × 6 templates, 8 legit types × 6 templates, fictional brands, noise (no diacritics, teencode) | 2,065 train | augmentation |
| Hand-written hard set ([`data/hard_test.jsonl`](data/hard_test.jsonl)): 30 scam (new tactics) + 30 legit (incl. genuine OTP notices and bank warnings) | 60 | robustness test |

Protocol: the real train set is de-duplicated (2,394 → 2,031), then split 85/15 into train/validation
with a fixed seed. Validation is used **only** for early stopping and for choosing thresholds. Test sets are
never used for any decision. Synthetic templates are split by template id, so no wording is shared between
synthetic train and synthetic test.

## Error analysis (TF-IDF+LR trained on real data, real test with duplicates removed: 22 FP, 6 FN)

- **False positives (22)** fall into three groups. (a) *Genuine* security and login messages ("Telegram code …",
  bank sign-up confirmations, device unlock alerts) share vocabulary with OTP scams. (b) Brand promotions and
  app-download links from real companies. (c) Short delivery and chat messages, which are rare in the training
  data. About 3 of them look like **label noise** (a gambling sign-up link and a debt-collection threat labelled
  legitimate). Separating (a) and (b) needs sender metadata (short code or brand), which the dataset does not have.
- **False negatives (6)** are newer framings: a fake "credit investigation department", fake police, a fake
  carrier "SIM standardisation" notice, a gambling link. Five of them score 0.49–0.71, just under the 0.74
  threshold. This supports showing a "suspicious" band in the UI instead of a hard yes/no, which the app does.
  The sixth is a loan ad in carrier format ("[QC] … Soan Y gui …") that looks like legitimate carrier ads.

## Browser demo (no server)

[`web/`](web/) is a static page that runs the TF-IDF + LR model fully in the browser. The model is exported
to a 0.44 MB JSON by `scripts/export_web_model.py`, and `normalize()`, TF-IDF and the red flags are ported to
JavaScript in `web/core.js`. A parity check (`python scripts/dump_parity.py && node web/check_parity.js`) shows
identical normalisation and a max probability difference of 0.000005 against Python on all 657 test messages.
A copy already sits in `docs/`, so turning on GitHub Pages from the `/docs` folder publishes it for free.
To try it locally, run `python -m http.server -d web` and open http://localhost:8000.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/train_eval.py          # trains all models, writes reports/ and models/ (~1.5 min on CPU)
pytest -q                             # 21 tests
streamlit run app.py                  # demo UI
python scripts/predict.py "Chuc mung ban trung thuong xe SH, nop phi 500k tai bit.ly/abc"
```

Optional LLM explanations: sign in with `ant auth login` (or set `ANTHROPIC_API_KEY`), then
`export SCAMGUARD_LLM=1`. The model defaults to `claude-opus-5-5` and can be changed with
`SCAMGUARD_LLM_MODEL`. Requests use server-side refusal fallbacks (`fallbacks="default"`).

## Project structure

```
src/scamguard/
  text.py         normalisation for Vietnamese SMS
  synth.py        synthetic data generator (template-split)
  data.py         loading, de-duplication, train/val split
  redflags.py     rule baseline + human-readable reasons
  baseline.py     TF-IDF + Logistic Regression
  torch_model.py  PyTorch fastText-style classifier
  llm.py          optional Claude explainer (structured output)
  pipeline.py     ScamGuard: ensemble + risk level + explanation
  metrics.py      precision/recall/F1/FPR/PR-AUC, threshold selection
notebooks/ finetune_transformers.ipynb (PhoBERT / ViSoBERT / XLM-R on Colab)
scripts/  train_eval.py · tune_torch.py · predict.py · export_web_model.py · dump_parity.py
web/      in-browser demo (index.html, core.js, model.json, check_parity.js)
tests/    unit tests (text, rules, data split, PyTorch train/save/load, LLM parsing with a fake client, pipeline)
reports/  results.md · metrics.json · tuning.json
```

## Transformer fine-tuning (Colab)

[`notebooks/finetune_transformers.ipynb`](notebooks/finetune_transformers.ipynb) fine-tunes pre-trained transformers
on exactly the same train/val/test split (the notebook asserts the split sizes). It uses a plain PyTorch loop with
class-weighted cross-entropy, AdamW with linear warmup, fp16 and per-epoch checkpoint selection on validation PR-AUC,
over 3 seeds, and measures batch-1 latency. Run on a Colab Tesla T4 (real data only, no synthetic augmentation),
results in [`reports/transformer_results.json`](reports/transformer_results.json):

| model (real data only) | params | F1 real (dedup) | PR-AUC real (dedup) | F1 hard set | CPU ms/msg | GPU ms/msg |
|---|---|---|---|---|---|---|
| TF-IDF + LR | 0.02M | **0.889** | **0.905** | 0.793 | **1.8** | – |
| PyTorch fastText | 4.2M | 0.818 ± 0.001 | 0.858 ± 0.006 | 0.765 ± 0.013 | 0.3 | – |
| XLM-RoBERTa-base (multilingual) | 278M | 0.825 ± 0.019 | 0.823 ± 0.039 | 0.729 ± 0.037 | 175 | 16.4 |
| ViSoBERT (Vietnamese social media) | 98M | 0.809 ± 0.015 | 0.850 ± 0.011 | 0.661 ± 0.033 | 213 | 14.6 |

**What this shows**

- Fine-tuned transformers did **not** beat TF-IDF + LR here, while being about 100× slower on CPU and thousands of times larger.
- All models reach about 0.99 PR-AUC on validation (split from the training file) but 0.82–0.91 on the released
  test file. So the test set differs from the training data (**distribution shift**), and the large models fit the
  training distribution best but transfer worse. They also choose very high thresholds on validation (0.78–0.98),
  which costs recall on test.
- With ~1,700 short messages, the strong lexical signal (links, amounts, "OTP", carrier ad formats) is already
  captured by n-grams. A transformer would likely need more and more varied data, or augmentation, to pay off.
- PhoBERT trained successfully in an earlier run (validation PR-AUC 0.99 after 4 epochs), but it is a gated model
  and was skipped in the final run, so it is not in the table.

## Limitations and next steps

- Labels in the real dataset combine *spam* (unwanted ads) and *scam* (fraud). A product would need separate
  classes, because blocking an ad and warning about fraud are different actions.
- No sender metadata (short code or brand name). In production, sender reputation would remove most false
  positives on genuine OTP and bank messages.
- Next: complete the PhoBERT run, try transformers with the synthetic augmentation and with
  domain-adaptive pre-training on unlabelled SMS, calibrate probabilities, add a multi-class scam-type head, and measure the LLM explanations with an LLM-as-judge rubric.

## Attribution

Real SMS data: *Vietnamese SMS Dataset with Quality Assurance*, Tran N. T. T., Le H. K., Nguyen M. T.,
Nguyen V. T., Mai H. D., https://github.com/HaiNam25023332/vietnamese_sms_dataset, licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Files are copied unchanged into `data/real/`;
see [`data/real/SOURCE.md`](data/real/SOURCE.md). Code: MIT. All brands in the synthetic data are fictional.
