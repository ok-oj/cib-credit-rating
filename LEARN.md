# How to read this repo

Read this one third. It is the same shape as the scorecard (load, model,
evaluate) but the interesting part is statistical, not engineering: two splits
that disagree, and why one of them lies.

First pass: about 90 minutes. The written report is the faster way in — read
`reports/cib-credit-rating.pdf` first, especially Parts 3 and 5.

## 0. Run it (10 min)

```bash
uv sync
uv run python -m cib_credit_rating.fetch_data
uv run cib-credit-rating
uv run cib-credit-rating --protocol temporal --cutoff 2015
```

Compare the two tables. The temporal one looks better. It is not.

## 1. `evaluate.py` — the whole point (40 min)

Read `grouped_cv`, then `temporal_split`, then `split_overlap`.

`split_overlap` exists because of a bug: the first version computed both the
firm-level and row-level overlap from the row-level series, so the CLI reported
91.2% of *firms* when 91.2% was the row share — and the written report
contradicted the README. The docstring explains the distinction; the test
`test_split_overlap_distinguishes_firms_from_rows` pins it with one long-history
firm and one unseen firm.

Check yourself: with 590 train firms and 584 test firms, 496 of which appear in
both, what is the firm-level overlap? And if those 496 firms own 91.2% of test
rows, why are the two numbers different?

## 2. `data.py` (20 min)

The 23-grade scale, the ordinal mapping, and `bucketed_rating`. Note the
validation: the published `Binary Rating` must agree with the derived label, or
the whole scale is wrong.

## 3. `model.py` (15 min)

Two pipelines. The logistic one one-hot encodes sector; the GBM one ordinal-
encodes and passes `categorical_features`. Read the `min_samples_leaf=40`
comment: 7,800 rows is small.

## 4. `cli.py` (20 min)

Three modes: binary grouped, binary temporal, ordinal. `--json` emits everything
the report needs. This is the file to copy when you build your own CLI.

## 5. `reports/` (20 min)

`build_report.py` reads `results_*.json` and composes the PDF spec — no number
is typed into prose. `render_pdf.py` wraps table cells. `check_layout.py` renders
every page and asserts no ink escapes the margin. That last one is a habit worth
copying: verify layout mechanically.

## Then what

- Re-run `--task ordinal` and look at the bucket distribution in
  `reports/diagnostics.txt`: the model predicts CCC-D for 0.8% of rows when 3.3%
  are rated there.
- Try `--cutoff 2013` and see how the temporal numbers move.
- Read Part 5 of the PDF again, now that you know what produced each number.

## What to ignore on a first pass

- The PDF rendering scripts. They are plumbing.
- `plots.py` styling constants.
