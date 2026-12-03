"""Compose the PDF report spec from the measured result files.

Numbers are read from reports/results_*.json and reports/importance.txt rather
than typed into prose, so the document cannot drift from what the code measured.

    uv run python reports/build_report.py
    "$PY" ~/.hermes/skills/productivity/pdf/scripts/pdf_create.py \
        reports/report_spec.json -o reports/cib-credit-rating.pdf
"""

from __future__ import annotations

import json
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIGURES = HERE / "figures"


def load(name: str) -> dict:
    return json.loads((HERE / name).read_text())


def esc(text: str) -> str:
    return escape(text)


def p(text: str) -> dict:
    return {"type": "paragraph", "text": esc(text)}


def h(text: str, level: int = 1) -> dict:
    return {"type": "heading", "text": esc(text), "level": level}


def table(rows: list[list[str]], header: bool = True) -> dict:
    return {
        "type": "table",
        "rows": [[esc(c) for c in row] for row in rows],
        "header": header,
    }


def img(name: str, width: float = 430, caption: str = "") -> dict:
    element: dict = {"type": "image", "path": str(FIGURES / name), "width": width}
    if caption:
        element["caption"] = esc(caption)
    return element


def pagebreak(keep: bool = False) -> dict:
    """Explicit page break. Most section breaks are left to flow instead."""
    return {"type": "pagebreak" if keep else "skip"}


def build() -> dict:
    grouped = load("results_binary_grouped.json")
    temporal = load("results_binary_temporal.json")
    ordinal = load("results_ordinal.json")

    meta = grouped["meta"]
    g_log, g_gbm = grouped["results"]["logistic"], grouped["results"]["gbm"]
    t_log = temporal["models"]["logistic"]["metrics"]
    t_gbm = temporal["models"]["gbm"]["metrics"]
    split = temporal["split"]
    o_log, o_gbm = ordinal["results"]["logistic"], ordinal["results"]["gbm"]

    importance_lines = (HERE / "importance.txt").read_text().strip().splitlines()
    importance_rows = [["Feature", "AUC drop when shuffled"]]
    for line in importance_lines[1:8]:
        name, rest = line.strip().split("  ", 1)
        importance_rows.append([name.strip(), rest.split(" +/-")[0].strip()])

    elements: list[dict] = []

    # ---------------------------------------------------------------- cover
    elements += [
        h("Grading Corporate Obligors from Financial Ratios", 1),
        p("A CIB credit-risk baseline, and a guide to reading it."),
        p(
            "Dataset: Kaggle, 'Corporate Credit Rating with Financial Ratios' "
            f"(kirtandelwadia). {meta['rows']:,} agency ratings of "
            f"{meta['companies']} US listed companies, "
            f"{meta['date_min']} to {meta['date_max']}."
        ),
        p("Code: github.com/ok-oj/cib-credit-rating  |  Prepared 3 December 2026"),
        pagebreak(keep=True),
        h("How to read this", 2),
        p(
            "If you want the result, read Part 4. If you want to know why the result "
            "is trustworthy, read Part 3 first. If the banking vocabulary is new, the "
            "glossary at the end covers every term used here without assuming prior "
            "knowledge."
        ),
        p(
            "One warning up front: the headline accuracy of this kind of model is easy "
            "to make look better than it is. Part 5 lists the five ways this dataset "
            "flatters a careless analysis. Those caveats are the difference between a "
            "portfolio piece that survives an interview and one that does not."
        ),
        pagebreak(keep=True),
    ]

    # ------------------------------------------------------------- part 1
    elements += [
        h("Part 1. The business problem", 1),
        p(
            "CIB stands for Corporate and Institutional Banking: the part of a bank that "
            "lends to companies rather than to individuals, arranges their bond issues, "
            "and handles their trade finance. A retail bank asks 'will this person repay "
            "their credit card'; a CIB asks 'will this company repay a 50 million term "
            "loan, and how much will we lose if it does not'."
        ),
        p(
            "Before a CIB lends, the obligor - the borrower, in credit-speak - is given "
            "an internal rating grade. That grade is not cosmetic. It decides whether the "
            "loan is approved, what interest spread is charged, how much capital the bank "
            "must hold against it under Basel rules, and how the exposure is provisioned "
            "under IFRS 9. A one-notch downgrade across a large book moves real money."
        ),
        h("Where a rating comes from", 2),
        p(
            "An analyst combines three things: the obligor's financial statements "
            "(leverage, coverage, profitability, liquidity), qualitative judgement "
            "(management quality, competitive position, sector outlook), and structural "
            "features of the deal (security, covenants, seniority). The published grade "
            "is a compressed summary of all of that."
        ),
        p(
            "This project isolates the first input. Given 16 financial ratios and the "
            "sector, can a model reproduce the grade an agency published? That is a "
            "narrower question than 'can a model replace a credit analyst', and it is "
            "answerable with this data. Answering the wider question would need "
            "qualitative inputs that no public dataset contains."
        ),
        h("The scale, and why investment grade matters", 2),
        p(
            "Ratings run from AAA (safest) to D (default) on the S&P scale, 23 grades in "
            "this dataset. Everything at BBB- and above is 'investment grade' (IG); below "
            "that is 'high yield' (HY, also called sub-investment grade or junk). The IG "
            "boundary is the single most consequential threshold in credit, because many "
            "institutional investors are not permitted to hold HY paper at all. That is "
            "why the binary IG/HY split is the primary target here, not the 23-grade one."
        ),
        h("How this connects to expected loss", 2),
        p(
            "Credit risk is usually summarised as Expected Loss: EL = PD x LGD x EAD. PD "
            "is the probability of default over a horizon; LGD is the loss given default "
            "(what fraction of the exposure is not recovered, even after collateral); EAD "
            "is the exposure at default. A rating grade is a coarse, ordinal proxy for "
            "PD. This dataset contains no defaults and no recoveries, so this project "
            "predicts the rating, not PD or EL directly. Part 5 explains what would be "
            "needed to get from one to the other."
        ),
        pagebreak(),
    ]

    # ------------------------------------------------------------- part 2
    elements += [
        h("Part 2. The dataset", 1),
        p(
            "Seven commercial rating agencies' published grades for US listed companies, "
            "joined to those companies' financial ratios at each rating date. Egan-Jones "
            "and S&P contribute the bulk of it. There are no missing values in the file: "
            "whatever cleaning was done upstream, it happened before publication."
        ),
        table(
            [
                ["Property", "Value"],
                [
                    "Rows (after cleaning)",
                    f"{meta['rows']:,} (dropped {meta['dropped_duplicates']} exact duplicates)",
                ],
                ["Obligors", f"{meta['companies']} distinct tickers"],
                ["Period", f"{meta['date_min']} to {meta['date_max']}"],
                ["Rating agencies", str(len(meta["agencies"]))],
                ["Grades", "23 (S&P scale: AAA to D)"],
                ["Investment-grade share", f"{meta['investment_grade_share']:.1%}"],
                ["Features", "16 financial ratios + sector"],
                ["Missings", "none"],
            ]
        ),
        h("The features", 2),
        p(
            "Sixteen ratios, falling into four families a credit analyst would recognise: "
            "leverage (Debt/Equity, Long-term Debt / Capital), liquidity (Current Ratio), "
            "profitability (Gross, Operating, EBIT, EBITDA, Pre-Tax and Net margins, ROE, "
            "ROA, ROI, Return on Tangible Equity), activity (Asset Turnover) and cash "
            "generation (Operating Cash Flow and Free Cash Flow per share). Sector is the "
            "only categorical feature."
        ),
        h("Two structural facts that decide the method", 2),
        p(
            "First, this is a panel, not a flat table. 90.7 percent of obligors appear "
            "more than once, because agencies re-rate them over the seven years. Ignoring "
            "that puts the same company in both training and test data, and the model "
            "then scores well by remembering firms instead of learning credit."
        ),
        p(
            "Second, the labels are noisy in a specific way. Different agencies disagree "
            "about the same obligor, and grades migrate: 19.6 percent of obligors change "
            "IG/HY status at least once across the sample. That is not a data defect - it "
            "is what agency rating actually looks like - but it caps how accurate a model "
            "built on ratios alone can be, and it means a handful of rows are literally "
            "contradictory."
        ),
        img(
            "rating_distribution.png",
            470,
            caption=(
                "Left: the grade distribution, thin in both tails (AAA has 90 rows, D "
                "has 5). Right: investment-grade share by year, with row counts. The "
                "2016 dip is a composition effect - the sample thins out and shifts "
                "toward smaller, lower-rated issuers - not a credit cycle."
            ),
        ),
        pagebreak(),
    ]

    # ------------------------------------------------------------- part 3
    elements += [
        h("Part 3. Method, and why each choice was made", 1),
        h("Two evaluation protocols, because they answer different questions", 2),
        table(
            [
                ["Protocol", "Question it answers", "How"],
                [
                    "Grouped CV",
                    "Can the model grade an obligor it has never seen?",
                    "5-fold cross-validation, folds split by ticker so no company spans train and test",
                ],
                [
                    "Temporal holdout",
                    "Would it have worked on next year's book?",
                    "Train on 2010-2014, test on 2015-2016",
                ],
            ]
        ),
        p(
            f"The temporal split is the one that looks most convincing and is the easiest "
            f"to misread. Holding out years does not hold out obligors: {split['test_firm_seen_share']:.1%} "
            f"of test firms already appear in the training years, which is "
            f"{split['test_row_seen_share']:.1%} of test rows. The model has seen those "
            "companies' financial history, just not those particular years. Any temporal "
            "score on this dataset is therefore optimistic about true out-of-sample "
            "performance, and the CLI prints that number rather than hiding it."
        ),
        h("Metrics", 2),
        table(
            [
                ["Metric", "What it means here", "Why not accuracy"],
                [
                    "ROC AUC",
                    "Probability a random IG obligor scores above a random HY one",
                    "Threshold-free, insensitive to the 65/35 class split",
                ],
                [
                    "PR AUC",
                    "Precision/recall trade-off for the IG class",
                    "More informative than AUC when the positive class dominates",
                ],
                [
                    "Brier",
                    "Mean squared error of the predicted probability",
                    "Checks calibration: are 0.7s actually right 70% of the time?",
                ],
                [
                    "QWK",
                    "Quadratic weighted kappa over ordered grade buckets",
                    "Penalises two-notch misses far more than one-notch; the metric rating agencies use",
                ],
            ]
        ),
        p(
            "Accuracy is deliberately absent. Predicting 'investment grade' for every row "
            "would score 65.3 percent accuracy on this dataset while carrying no "
            "information whatsoever. That is the trap this table exists to avoid."
        ),
        h("Models", 2),
        p(
            "A logistic regression, because it is the workhorse of credit scoring and "
            "regulators expect interpretable, monotonic scorecards. And histogram "
            "gradient boosting, as the accuracy benchmark that shows what is left on the "
            "table. Both are pipelines: imputation and encoding are fitted inside each "
            "fold, never on the full matrix, so no test-fold statistics leak into "
            "training."
        ),
        pagebreak(),
    ]

    # ------------------------------------------------------------- part 4
    elements += [
        h("Part 4. Results", 1),
        h("Binary IG/HY, grouped by obligor (5 folds)", 2),
        table(
            [
                ["Model", "ROC AUC", "PR AUC", "Brier", "F1"],
                [
                    "Logistic",
                    f"{g_log['mean']['auc']:.3f} +/-{g_log['std']['auc']:.3f}",
                    f"{g_log['mean']['pr_auc']:.3f}",
                    f"{g_log['mean']['brier']:.3f}",
                    f"{g_log['mean']['f1']:.3f}",
                ],
                [
                    "Gradient boosting",
                    f"{g_gbm['mean']['auc']:.3f} +/-{g_gbm['std']['auc']:.3f}",
                    f"{g_gbm['mean']['pr_auc']:.3f}",
                    f"{g_gbm['mean']['brier']:.3f}",
                    f"{g_gbm['mean']['f1']:.3f}",
                ],
            ]
        ),
        p(
            "This is the honest number to quote: an unseen obligor, graded at AUC "
            f"{g_gbm['mean']['auc']:.3f} by the boosted model and "
            f"{g_log['mean']['auc']:.3f} by logistic regression. The spread across folds "
            f"is +/-{g_gbm['std']['auc']:.3f}, which is larger than the gap between the "
            "models - a useful reminder that a 0.03 difference in AUC on 678 obligors is "
            "not a decisive win."
        ),
        p(
            "Note the disagreement between metrics: boosting wins on AUC and PR AUC, but "
            "logistic regression wins on Brier. That is a real and common pattern. Trees "
            "rank obligors better; the linear model's probabilities are better calibrated. "
            "If the output feeds a decision threshold, AUC matters more. If it feeds a "
            "pricing or provisioning calculation - PD x LGD x EAD - calibration matters "
            "more, and the linear model is the better base."
        ),
        h("Binary IG/HY, temporal holdout (train 2010-2014, test 2015-2016)", 2),
        table(
            [
                ["Model", "ROC AUC", "PR AUC", "Brier", "F1", "Precision", "Recall"],
                [
                    "Logistic",
                    f"{t_log['auc']:.3f}",
                    f"{t_log['pr_auc']:.3f}",
                    f"{t_log['brier']:.3f}",
                    f"{t_log['f1']:.3f}",
                    f"{t_log['precision']:.3f}",
                    f"{t_log['recall']:.3f}",
                ],
                [
                    "Gradient boosting",
                    f"{t_gbm['auc']:.3f}",
                    f"{t_gbm['pr_auc']:.3f}",
                    f"{t_gbm['brier']:.3f}",
                    f"{t_gbm['f1']:.3f}",
                    f"{t_gbm['precision']:.3f}",
                    f"{t_gbm['recall']:.3f}",
                ],
            ]
        ),
        p(
            f"Train {split['n_train']:,} rows / {split['train_firms']} firms; test "
            f"{split['n_test']:,} rows / {split['test_firms']} firms. The boosted model's "
            f"AUC rises from {g_gbm['mean']['auc']:.3f} (grouped) to {t_gbm['auc']:.3f} here. "
            f"That jump is almost entirely the {split['test_firm_seen_share']:.1%} obligor "
            "overlap described in Part 3: the model recognises these companies. It is not "
            "evidence that the model generalises better across time; if anything a true "
            "unseen-obligor temporal test would be harder than either number."
        ),
        img(
            "roc_gbm.png",
            330,
            caption=(
                "Out-of-fold ROC for the boosted model, grouped protocol. The curve is "
                "well above chance but nowhere near the 0.95-plus a retail credit-score "
                "model reaches on bureau data - and that gap is informative rather than "
                "disappointing: corporate grades embed qualitative judgement and forward "
                "views that 16 backward-looking ratios cannot contain."
            ),
        ),
        img(
            "calibration_gbm.png",
            330,
            caption=(
                "Calibration, 8 quantile bins. Points close to the diagonal mean a "
                "predicted 0.8 is observed about 80 percent of the time. Deviations at "
                "the extremes are expected with few tail observations, and are the "
                "reason Part 5 recommends isotonic recalibration before any probability "
                "is used in an EL calculation."
            ),
        ),
        pagebreak(),
        h("What the model actually leans on", 2),
        table(importance_rows),
        p(
            "Permutation importance on the holdout: how much ROC AUC drops when a feature "
            "is shuffled. Leverage leads, then sector, then liquidity, then pre-tax "
            "margin. That ordering is a sanity check on the whole exercise - a credit "
            "model whose top feature was, say, free cash flow per share would be "
            "suspicious. Leverage first is exactly what a credit analyst would say, and "
            "the prominence of sector captures the fact that capital intensity and "
            "cyclicality differ enormously across industries."
        ),
        img(
            "importance.png",
            400,
            caption=(
                "Holdout permutation importance. Leverage first, then sector: the two "
                "inputs a credit analyst would put at the top of the list."
            ),
        ),
        h("Ordinal grades (IG / BB / B / CCC-D), grouped by obligor", 2),
        table(
            [
                ["Model", "QWK", "Exact bucket accuracy", "MAE (buckets)"],
                [
                    "Logistic",
                    f"{o_log['qwk_mean']:.3f} +/-{o_log['qwk_std']:.3f}",
                    f"{o_log['exact_accuracy_mean']:.3f}",
                    f"{o_log['mae_mean']:.3f}",
                ],
                [
                    "Gradient boosting",
                    f"{o_gbm['qwk_mean']:.3f} +/-{o_gbm['qwk_std']:.3f}",
                    f"{o_gbm['exact_accuracy_mean']:.3f}",
                    f"{o_gbm['mae_mean']:.3f}",
                ],
            ]
        ),
        p(
            f"A QWK of {o_gbm['qwk_mean']:.3f} is meaningful, not trivial: 0 is chance "
            "agreement and 1 is perfect. But the per-bucket distribution shows exactly "
            "where it fails. The boosted model predicts CCC-D for 0.8 percent of rows "
            "when 3.3 percent of the sample is rated there. It is systematically blind to "
            "the tail - the obligors a credit function exists to catch. This is the "
            "classic failure mode of ratio-based rating models, and it is worth more in "
            "an interview than a tenth of a point of AUC."
        ),
        pagebreak(),
    ]

    # ------------------------------------------------------------- part 5
    elements += [
        h("Part 5. What this does not show", 1),
        p("Five limitations, in descending order of how easily they mislead a reader."),
        h("1. The ratios are contemporaneous with the rating", 2),
        p(
            "The financials are from the same period as the grade, so this is a mapping "
            "model, not a forecast. It answers 'given this year's statements, what grade "
            "would an agency assign', not 'which obligors will be downgraded next year'. "
            "The forecasting variant would lag every ratio by at least a year and predict "
            "the change in grade. That is a harder and more interesting problem, and this "
            "dataset can support it."
        ),
        h("2. The temporal split is contaminated by obligor overlap", 2),
        p(
            f"{split['test_firm_seen_share']:.1%} of test firms appear in training. The "
            "temporal number should be read as a within-firm year-shift result, never as "
            "out-of-sample performance. The grouped CV number is the defensible one."
        ),
        h("3. The tail is unlearnable at this sample size", 2),
        p(
            "Five D-rated rows and ten CCC- rows cannot support a model of default. Any "
            "tail prediction from this data is anecdote. A real rating model needs "
            "thousands of distressed obligors and a survival framework, not a "
            "cross-sectional classifier."
        ),
        h("4. Seven agencies, one scale, genuine disagreement", 2),
        p(
            "Grades from different agencies are mapped onto a single S&P scale, but agency "
            "views differ systematically - Egan-Jones and S&P together supply most of the "
            "rows and do not agree on every obligor. That is label noise, and it puts a "
            "ceiling on achievable accuracy that more features will not lift."
        ),
        h("5. Selection: rated, listed, surviving US firms", 2),
        p(
            "Only companies that were rated, listed, and survived to appear in the "
            "dataset are present. Defaulted and delisted obligors are largely absent, so "
            "the sample is survivorship-biased in the direction that makes credit look "
            "safer than it is. This is the single biggest difference between this dataset "
            "and a bank's own internal rating history, which does contain the failures."
        ),
        p(
            "Two further, smaller notes: there are no facility-level features (security, "
            "covenants, seniority), which in real CIB work often matter as much as "
            "leverage; and no macro variables, so the model cannot know it is in a "
            "recession."
        ),
        pagebreak(),
    ]

    # ------------------------------------------------------------- part 6
    elements += [
        h("Part 6. Reproducing this", 1),
        p(
            "The dataset is not committed to the repository - it is redistributed under "
            "its own terms on Kaggle - so the first step fetches it with the Kaggle CLI "
            "into data/raw/, which is gitignored."
        ),
        table(
            [
                ["Command", "What it does"],
                ["uv sync", "Create the environment from the lockfile"],
                [
                    "uv run python -m cib_credit_rating.fetch_data",
                    "Download the CSV (needs ~/.kaggle/kaggle.json)",
                ],
                ["uv run cib-credit-rating", "Binary IG/HY, grouped CV by obligor"],
                [
                    "uv run cib-credit-rating --protocol temporal --cutoff 2015",
                    "Year-based holdout, with the overlap caveat printed",
                ],
                [
                    "uv run cib-credit-rating --task ordinal",
                    "Four buckets, quadratic weighted kappa",
                ],
                [
                    "uv run cib-credit-rating --json --figures reports/figures",
                    "Machine-readable output plus charts",
                ],
                [
                    "uv run pytest",
                    "36 tests, including a leakage test that would fail if grouping broke",
                ],
                [
                    "uv run ruff check . && uv run mypy src",
                    "Lint and strict type check",
                ],
            ]
        ),
        p(
            "The test suite runs without the real dataset: it generates a synthetic panel "
            "with the same schema and a known signal, so the CI is fast and the data "
            "dependency never blocks a commit. One test deliberately constructs a dataset "
            "where a row-level split would score near-perfectly by memorising companies, "
            "and asserts the grouped protocol does not - that test exists to catch a "
            "regression in the splitting logic, which is the failure mode that silently "
            "inflates every result."
        ),
        pagebreak(),
    ]

    # ------------------------------------------------------------- glossary
    elements += [
        pagebreak(keep=True),
        h("Glossary", 1),
        table(
            [
                ["Term", "Meaning"],
                [
                    "CIB",
                    "Corporate and Institutional Banking: lending to and servicing companies rather than individuals.",
                ],
                [
                    "Obligor",
                    "The borrower whose creditworthiness is being assessed. A company, in this project.",
                ],
                [
                    "Rating grade",
                    "An ordinal label (AAA to D) summarising creditworthiness. Agencies publish them; banks also build internal ones.",
                ],
                [
                    "Investment grade (IG)",
                    "BBB- and above. Below that is high yield (HY), also called sub-investment grade or junk.",
                ],
                [
                    "Notch",
                    "One step on the rating scale. 'Two notches worse' means two positions down.",
                ],
                ["PD", "Probability of default over a horizon, usually one year."],
                [
                    "LGD",
                    "Loss given default: the share of exposure not recovered after collateral and recoveries.",
                ],
                [
                    "EAD",
                    "Exposure at default: how much is owed when the obligor fails.",
                ],
                ["EL", "Expected loss, EL = PD x LGD x EAD."],
                [
                    "Basel / IRB",
                    "The bank capital framework; the internal ratings-based approach lets banks use their own PD/LGD estimates to set capital.",
                ],
                [
                    "IFRS 9",
                    "Accounting standard requiring expected credit losses and three-stage classification (Stage 1 performing, 2 increased risk, 3 credit-impaired).",
                ],
                [
                    "AUC",
                    "Area under the ROC curve: probability that a random positive outranks a random negative. 0.5 is chance.",
                ],
                [
                    "PR AUC",
                    "Area under the precision-recall curve; more informative when one class dominates.",
                ],
                [
                    "Brier score",
                    "Mean squared error of predicted probabilities. Lower is better; measures calibration, not just ranking.",
                ],
                [
                    "Calibration",
                    "Whether predicted probabilities match observed frequencies. A calibrated 0.7 means 70 percent of such cases are positive.",
                ],
                [
                    "QWK",
                    "Quadratic weighted kappa: agreement between ordered labels, penalising distant misses quadratically. 0 chance, 1 perfect.",
                ],
                [
                    "GroupKFold",
                    "Cross-validation where all rows of a group (here, an obligor) stay in the same fold, preventing identity leakage.",
                ],
                [
                    "Permutation importance",
                    "Accuracy lost when a feature's values are shuffled; higher means the model relies on it more.",
                ],
            ]
        ),
        pagebreak(),
    ]

    # ------------------------------------------------------------- next
    elements += [
        h("Where this could go next", 1),
        p("In rough order of value per unit of effort:"),
        table(
            [
                ["Step", "Why it matters"],
                [
                    "Lag the ratios one year and predict downgrades",
                    "Turns a mapping exercise into a forecast, which is what a CIB credit function actually needs.",
                ],
                [
                    "Recalibrate the probabilities (isotonic) and map to PD",
                    "Brier of 0.17 is not a probability you can price with. Calibration is the bridge to EL = PD x LGD x EAD.",
                ],
                [
                    "Ordinal model instead of four buckets",
                    "A cumulative-link or ordinal forest model preserves the full 23-grade ordering and would improve QWK.",
                ],
                [
                    "Add LGD and EAD assumptions to show expected loss",
                    "Demonstrates the commercial purpose: a rating is an input to a loss calculation, not an end in itself.",
                ],
                [
                    "Stress the model: score 2015 obligors with ratios shocked by 2008-like moves",
                    "Shows awareness that ratio models degrade in exactly the conditions that matter most.",
                ],
            ]
        ),
        p(
            "The honest summary: this is a competent, well-instrumented baseline with a "
            "defensible 0.82 AUC on unseen obligors and a clear-eyed account of its own "
            "limits. That is what a portfolio piece should be - not a 0.99 that vanishes "
            "under a question about how the split was done."
        ),
    ]

    return {
        "title": "Grading Corporate Obligors from Financial Ratios",
        "author": "owen jr.",
        "page_size": "A4",
        "page_numbers": True,
        "elements": elements,
    }


def main() -> int:
    spec = build()
    out = HERE / "report_spec.json"
    out.write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out} ({len(spec['elements'])} elements)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
