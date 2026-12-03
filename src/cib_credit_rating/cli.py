"""Command-line entry point.

uv run cib-credit-rating                      # binary IG/HY, grouped CV
uv run cib-credit-rating --protocol temporal  # train <=2014, test 2015-16
uv run cib-credit-rating --task ordinal       # 4 buckets, quadratic kappa
uv run cib-credit-rating --json --figures reports/figures
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from rich.console import Console
from rich.table import Table
from sklearn.pipeline import Pipeline

from cib_credit_rating import plots
from cib_credit_rating.data import (
    BUCKETS,
    RatingFrame,
    feature_matrix,
    load_ratings,
)
from cib_credit_rating.evaluate import (
    CVResult,
    evaluate_binary,
    evaluate_ordinal,
    grouped_cv,
    temporal_split,
)
from cib_credit_rating.model import MODEL_BUILDERS


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cib-credit-rating",
        description="Grade corporate obligors from financial ratios.",
    )
    p.add_argument("--data", type=Path, default=None, help="path to the raw CSV")
    p.add_argument("--task", choices=("binary", "ordinal"), default="binary")
    p.add_argument("--protocol", choices=("grouped", "temporal"), default="grouped")
    p.add_argument("--cutoff", type=int, default=2015, help="first holdout year")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument(
        "--models", default="logistic,gbm", help="comma-separated model names"
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--figures", type=Path, default=None, help="directory for PNG figures"
    )
    p.add_argument("--json", action="store_true", help="machine-readable output")
    return p


def _meta(rf: RatingFrame, args: argparse.Namespace) -> dict[str, Any]:
    df = rf.frame
    return {
        "rows": rf.n_rows,
        "companies": rf.n_companies,
        "agencies": list(rf.agencies),
        "dropped_duplicates": rf.n_rows_dropped_duplicates,
        "date_min": str(df["Rating Date"].min().date()),
        "date_max": str(df["Rating Date"].max().date()),
        "investment_grade_share": round(float(df["is_investment_grade"].mean()), 4),
        "task": args.task,
        "protocol": args.protocol,
        "cutoff_year": args.cutoff,
    }


def _binary_grouped(
    rf: RatingFrame, names: list[str], args: argparse.Namespace
) -> dict[str, Any]:
    X, cats = feature_matrix(rf.frame)
    y = rf.frame["is_investment_grade"].to_numpy(dtype=np.int64)
    groups: NDArray[np.object_] = rf.frame["Ticker"].to_numpy(dtype=object)
    out: dict[str, Any] = {}
    for name in names:
        builder = MODEL_BUILDERS[name]
        factory = partial(builder, list(X.columns), cats, args.seed)
        result: CVResult = grouped_cv(factory, X, y, groups, args.folds)
        out[name] = result.as_dict()
        if args.figures is not None:
            labels, scores = result.oof_labels, result.oof_scores
            assert labels is not None and scores is not None  # set by grouped_cv
            plots.roc_plot(
                labels,
                scores,
                args.figures / f"roc_{name}.png",
                name,
            )
            plots.calibration_plot(
                labels,
                scores,
                args.figures / f"calibration_{name}.png",
            )
    return out


def _binary_temporal(
    rf: RatingFrame, names: list[str], args: argparse.Namespace
) -> dict[str, Any]:
    train, test = temporal_split(rf.frame, args.cutoff)
    X_tr, cats = feature_matrix(train)
    X_te, _ = feature_matrix(test)
    y_tr = train["is_investment_grade"].to_numpy(dtype=np.int64)
    y_te = test["is_investment_grade"].to_numpy(dtype=np.int64)
    out: dict[str, Any] = {}
    for name in names:
        model: Pipeline = MODEL_BUILDERS[name](list(X_tr.columns), cats, args.seed)
        model.fit(X_tr, y_tr)
        metrics = evaluate_binary(model, X_te, y_te)
        out[name] = {"metrics": metrics.as_dict()}
        if args.figures is not None:
            scores = model.predict_proba(X_te)[:, 1]
            plots.roc_plot(y_te, scores, args.figures / f"roc_{name}.png", name)
            plots.calibration_plot(
                y_te, scores, args.figures / f"calibration_{name}.png"
            )
            if name == "gbm":
                plots.importance_plot(
                    model, X_te, y_te, args.figures / "importance.png"
                )

    train_firms = set(train["Ticker"])
    test_firms = test["Ticker"]
    return {
        "split": {
            "n_train": int(len(train)),
            "n_test": int(len(test)),
            "train_firms": int(train["Ticker"].nunique()),
            "test_firms": int(test_firms.nunique()),
            # Critical caveat: a temporal split holds out YEARS, not obligors.
            "test_firm_seen_share": round(
                float(test_firms.isin(train_firms).mean()), 4
            ),
            "test_row_seen_share": round(
                float(test["Ticker"].isin(train_firms).mean()), 4
            ),
        },
        "models": out,
    }


def _ordinal(
    rf: RatingFrame, names: list[str], args: argparse.Namespace
) -> dict[str, Any]:
    frame = rf.frame.copy()
    frame["bucket_ordinal"] = frame["bucket"].map({b: i for i, b in enumerate(BUCKETS)})
    X, cats = feature_matrix(frame)
    y = frame["bucket_ordinal"].to_numpy(dtype=np.int64)
    groups: NDArray[np.object_] = frame["Ticker"].to_numpy(dtype=object)

    out: dict[str, Any] = {}
    from sklearn.model_selection import GroupKFold

    for name in names:
        scores: list[float] = []
        accs: list[float] = []
        maes: list[float] = []
        splitter = GroupKFold(n_splits=args.folds)
        for tr, te in splitter.split(X, y, groups):
            model = MODEL_BUILDERS[name](list(X.columns), cats, args.seed)
            model.fit(X.iloc[tr], y[tr])
            preds = model.predict(X.iloc[te]).astype(np.int64)
            m = evaluate_ordinal(y[te], preds, n_classes=len(BUCKETS))
            scores.append(m.qwk)
            accs.append(m.exact_accuracy)
            maes.append(m.mean_absolute_error)
        out[name] = {
            "qwk_mean": float(np.mean(scores)),
            "qwk_std": float(np.std(scores)),
            "exact_accuracy_mean": float(np.mean(accs)),
            "mae_mean": float(np.mean(maes)),
            "n": int(len(y)),
        }
    return out


def _print_binary_grouped(meta: dict[str, Any], results: dict[str, Any]) -> None:
    console = Console()
    console.print(
        f"[bold]{meta['rows']:,} rows[/] / {meta['companies']} obligors, "
        f"{meta['date_min']} to {meta['date_max']}"
    )
    table = Table(title="Binary IG/HY, grouped CV by obligor (mean +/- sd over folds)")
    table.add_column("model")
    for col in ("AUC", "PR-AUC", "Brier", "F1"):
        table.add_column(col, justify="right")
    for name, payload in results.items():
        mean = payload["mean"]
        std = payload["std"]
        table.add_row(
            name,
            f"{mean['auc']:.3f} +/-{std['auc']:.3f}",
            f"{mean['pr_auc']:.3f} +/-{std['pr_auc']:.3f}",
            f"{mean['brier']:.3f} +/-{std['brier']:.3f}",
            f"{mean['f1']:.3f} +/-{std['f1']:.3f}",
        )
    console.print(table)


def _print_temporal(split: dict[str, Any], results: dict[str, Any]) -> None:
    console = Console()
    train_line = (
        f"[bold]Train[/] years before cutoff: {split['n_train']:,} rows "
        f"/ {split['train_firms']} firms"
    )
    test_line = f"[bold]Test[/] {split['n_test']:,} rows / {split['test_firms']} firms"
    console.print(f"{train_line}    {test_line}")

    caveat = (
        f"{split['test_firm_seen_share']:.1%} of test firms also appear in the "
        f"training years ({split['test_row_seen_share']:.1%} of test rows), so this "
        "measures year-shift, not unseen obligors. "
        "Use --protocol grouped for unseen-obligor performance."
    )
    console.print(f"[yellow]Caveat:[/] {caveat}")
    table = Table(title="Binary IG/HY, temporal holdout (unseen years)")
    table.add_column("model")
    for col in ("AUC", "PR-AUC", "Brier", "F1", "precision", "recall"):
        table.add_column(col, justify="right")
    for name, payload in results.items():
        m = payload["metrics"]
        table.add_row(
            name,
            f"{m['auc']:.3f}",
            f"{m['pr_auc']:.3f}",
            f"{m['brier']:.3f}",
            f"{m['f1']:.3f}",
            f"{m['precision']:.3f}",
            f"{m['recall']:.3f}",
        )
    console.print(table)


def _print_ordinal(results: dict[str, Any]) -> None:
    console = Console()
    table = Table(title="Ordinal grades (IG / BB / B / CCC-D), grouped CV by obligor")
    table.add_column("model")
    table.add_column("QWK", justify="right")
    table.add_column("exact acc", justify="right")
    table.add_column("MAE (buckets)", justify="right")
    for name, payload in results.items():
        table.add_row(
            name,
            f"{payload['qwk_mean']:.3f} +/-{payload['qwk_std']:.3f}",
            f"{payload['exact_accuracy_mean']:.3f}",
            f"{payload['mae_mean']:.3f}",
        )
    console.print(table)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    names = [n.strip() for n in args.models.split(",") if n.strip()]
    unknown = [n for n in names if n not in MODEL_BUILDERS]
    if unknown:
        raise SystemExit(
            f"unknown model(s): {unknown}; choose from {sorted(MODEL_BUILDERS)}"
        )

    rf = load_ratings(args.data)
    meta = _meta(rf, args)

    if args.task == "ordinal":
        results = _ordinal(rf, names, args)
        if args.json:
            print(json.dumps({"meta": meta, "results": results}, indent=2))
        else:
            _print_ordinal(results)
        return 0

    if args.protocol == "temporal":
        temporal = _binary_temporal(rf, names, args)
        if args.json:
            print(json.dumps({"meta": meta, **temporal}, indent=2))
        else:
            _print_temporal(temporal["split"], temporal["models"])
        return 0

    results = _binary_grouped(rf, names, args)
    if args.json:
        print(json.dumps({"meta": meta, "results": results}, indent=2))
    else:
        _print_binary_grouped(meta, results)

    if args.figures is not None:
        plots.rating_distribution_plot(
            rf.frame, args.figures / "rating_distribution.png"
        )
        if not args.json:
            Console().print(f"figures written to {args.figures}")
    return 0
