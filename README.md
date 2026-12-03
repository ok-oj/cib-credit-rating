# cib-credit-rating

[![ci](https://github.com/ok-oj/cib-credit-rating/actions/workflows/ci.yml/badge.svg)](https://github.com/ok-oj/cib-credit-rating/actions/workflows/ci.yml)

Grading corporate obligors from financial ratios — a worked **CIB (corporate &
institutional banking) credit-risk baseline**.

Given 16 financial ratios and a sector, can a model reproduce the credit rating
an agency published? This repo answers that with two evaluation protocols that
are usually conflated, and reports where the answer is weaker than it looks.

- Dataset: [Corporate Credit Rating with Financial Ratios](https://www.kaggle.com/datasets/kirtandelwadia/corporate-credit-rating-with-financial-ratios) (kirtandelwadia)
- 7,800 agency ratings · 678 US listed companies · 2010-04 to 2016-12 · 23 S&P grades · no missing values
- 36 tests · strict mypy · ruff · 11-page written report (`reports/cib-credit-rating.pdf`)

## Headline result

Grouped cross-validation by obligor (an unseen company, 5 folds):

| Model | ROC AUC | PR AUC | Brier | F1 |
|---|---|---|---|---|
| Logistic regression | 0.787 ± 0.014 | 0.848 | 0.173 | 0.832 |
| Gradient boosting | 0.816 ± 0.030 | 0.879 | 0.180 | 0.815 |

Across ordered grade buckets (IG / BB / B / CCC-D), gradient boosting reaches
**QWK 0.499 ± 0.042** — real ordered skill, but blind to the tail: it predicts
CCC-D for 0.8% of rows when 3.3% of the sample is rated there.

Note the metric disagreement: boosting ranks better (AUC, PR AUC), logistic
regression is better calibrated (Brier). For a PD that feeds
`EL = PD × LGD × EAD`, calibration matters more than ranking.

## Why two protocols

Most published notebooks on this dataset split rows at random. 90.7% of
companies appear more than once, so that puts the same firm in train and test
and scores it by memory. This repo reports:

| Protocol | Question | Honest answer |
|---|---|---|
| `--protocol grouped` | Can it grade an obligor it has never seen? | **AUC 0.816** — the number to quote |
| `--protocol temporal` | Would it have worked on next year's book? | AUC 0.884, but see the caveat |

The temporal split holds out **years, not obligors**: 84.9% of test firms are
already present in the training years (91.2% of test rows). The CLI prints that
figure on every run rather than letting a 0.884 be mistaken for out-of-sample
performance. A test asserts the caveat is present in the output.

## Quick start

```bash
uv sync
uv run python -m cib_credit_rating.fetch_data   # needs ~/.kaggle/kaggle.json
uv run cib-credit-rating                        # binary IG/HY, grouped CV
uv run cib-credit-rating --protocol temporal    # year holdout + overlap caveat
uv run cib-credit-rating --task ordinal         # 4 buckets, quadratic kappa
uv run cib-credit-rating --json --figures reports/figures
```

```
 Binary IG/HY, grouped CV by obligor (mean +/- sd over folds)
┏━━━━━━━━━━┳━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
┃ model    ┃           AUC ┃        PR-AUC ┃         Brier ┃            F1 ┃
┡━━━━━━━━━━╇━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
│ logistic │ 0.787 +/-0.014 │         0.848 │         0.173 │         0.832 │
│ gbm      │ 0.816 +/-0.030 │         0.879 │         0.180 │         0.815 │
└──────────┴───────────────┴───────────────┴───────────────┴───────────────┘
```

## What the model leans on

Holdout permutation importance (AUC drop when a feature is shuffled):

| Feature | AUC drop |
|---|---|
| Long-term Debt / Capital | +0.0736 |
| Sector | +0.0557 |
| Current Ratio | +0.0465 |
| Pre-Tax Profit Margin | +0.0381 |
| EBITDA Margin | +0.0296 |

Leverage first, then sector, then liquidity — the ordering a credit analyst
would expect, which is itself a check that nothing is badly wrong.

## What this does *not* show

1. **The ratios are contemporaneous with the rating.** This maps financials to
   a grade; it does not forecast a downgrade. The forecasting variant needs
   lagged features.
2. **The temporal split leaks obligor identity** (84.9%). Grouped CV is the
   defensible number.
3. **The tail is unlearnable here.** Five D-rated rows cannot support a default
   model.
4. **Seven agencies, one scale.** Agency disagreement on the same obligor is
   label noise that caps achievable accuracy.
5. **Survivorship bias.** Rated, listed, surviving US firms only; defaulted and
   delisted obligors are largely absent.

## Layout

```
src/cib_credit_rating/
  data.py        load_ratings() -> RatingFrame, S&P scale, buckets, feature matrix
  model.py       build_logistic() / build_gbm() -> Pipelines
  evaluate.py    metrics, grouped_cv(GroupKFold), temporal_split, QWK
  cli.py         argparse + rich tables, --json, --figures
  plots.py       ROC, calibration, rating distribution, permutation importance
  fetch_data.py  Kaggle CLI download into data/raw (gitignored)
tests/           36 tests; synthetic panel fixture, no dataset needed
reports/
  cib-credit-rating.pdf   the written report
  build_report.py         composes the report spec from the result JSONs
  render_pdf.py           renders it (wrapping table cells, captions, page numbers)
  results_*.json          measured outputs the report quotes
  diagnostics.py          obligor overlap + ordinal prediction distribution
  importance.py           permutation importance
```

## Development

```bash
uv run pytest                              # 36 tests
uv run ruff check . && uv run mypy src     # lint + strict types
```

The test suite runs without the dataset: `tests/conftest.py` generates a
synthetic panel with the same schema and a learnable signal. One test
deliberately builds a dataset where a row-level split would score near-perfectly
by memorising companies, and asserts the grouped protocol does not — that test
guards the failure mode that silently inflates every other number.

## Rebuilding the report

The renderer needs `reportlab`, `pdfplumber` and `pypdfium2`. They are not
runtime dependencies, so they live in a throwaway environment:

```bash
python -m venv .venv-docs
.venv-docs/bin/pip install reportlab pdfplumber pypdfium2

uv run python reports/build_report.py                    # composes the spec from result JSON
.venv-docs/bin/python reports/render_pdf.py reports/report_spec.json \
    -o reports/cib-credit-rating.pdf
.venv-docs/bin/python reports/check_layout.py reports/cib-credit-rating.pdf  # asserts no overflow
```

The report reads its numbers from `reports/results_*.json` rather than
hard-coding them, so it cannot drift from the measurements.

## Data and licence

The dataset is fetched at runtime and **not committed** — it is redistributed
under its own terms on Kaggle. `data/raw/` is gitignored. Check the Kaggle
dataset page for the current licence before redistributing anything derived
from it.

## Next steps

Lag the ratios and predict downgrades; recalibrate (isotonic) and map to PD so
`EL = PD × LGD × EAD` becomes computable; move from four buckets to a proper
ordinal model over all 23 grades; add LGD/EAD assumptions; stress-score 2015
obligors with 2008-like ratio shocks.
