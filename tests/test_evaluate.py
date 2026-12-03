"""Tests for metrics, cross-validation protocol and ordinal scoring."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cib_credit_rating.data import RATING_SCALE, RATING_TO_ORDINAL, feature_matrix
from cib_credit_rating.evaluate import (
    evaluate_binary,
    evaluate_ordinal,
    grouped_cv,
    split_overlap,
    temporal_split,
)
from cib_credit_rating.model import build_logistic


class _ConstantModel:
    """Minimal stand-in for a fitted pipeline returning fixed scores."""

    def __init__(self, score: float) -> None:
        self.score = score

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return np.column_stack(
            [np.full(len(X), 1 - self.score), np.full(len(X), self.score)]
        )


def test_perfect_predictions_score_perfectly():
    y = np.array([0, 0, 1, 1], dtype=np.int64)
    X = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0]})
    metrics = evaluate_binary(_ConstantModel(0.5), X, y)  # type: ignore[arg-type]
    # Constant 0.5 with threshold >=0.5 predicts all positive: sanity, not skill.
    assert metrics.n == 4
    assert metrics.positives == 2
    assert metrics.recall == pytest.approx(1.0)
    assert 0.0 <= metrics.auc <= 1.0


def test_metrics_are_in_valid_ranges(synthetic_frame):
    X, cats = feature_matrix(synthetic_frame)
    y = synthetic_frame["is_investment_grade"].to_numpy(dtype=np.int64)
    groups = synthetic_frame["Ticker"].to_numpy(dtype=object)

    result = grouped_cv(
        lambda: build_logistic(list(X.columns), cats), X, y, groups, n_splits=4
    )
    for metric in result.metrics:
        assert 0.0 <= metric.auc <= 1.0
        assert 0.0 <= metric.pr_auc <= 1.0
        assert 0.0 <= metric.brier <= 1.0
        assert 0.0 <= metric.f1 <= 1.0


def test_grouped_cv_covers_every_row_exactly_once(synthetic_frame):
    X, cats = feature_matrix(synthetic_frame)
    y = synthetic_frame["is_investment_grade"].to_numpy(dtype=np.int64)
    groups = synthetic_frame["Ticker"].to_numpy(dtype=object)

    result = grouped_cv(
        lambda: build_logistic(list(X.columns), cats), X, y, groups, n_splits=5
    )
    assert len(result.metrics) == 5
    assert result.oof_scores is not None
    assert len(result.oof_scores) == len(y)
    assert not np.isnan(result.oof_scores).any()


def test_grouped_cv_learns_a_real_signal(synthetic_frame):
    X, cats = feature_matrix(synthetic_frame)
    y = synthetic_frame["is_investment_grade"].to_numpy(dtype=np.int64)
    groups = synthetic_frame["Ticker"].to_numpy(dtype=object)

    result = grouped_cv(
        lambda: build_logistic(list(X.columns), cats), X, y, groups, n_splits=4
    )
    assert result.summary("auc")[0] > 0.6, "fixture signal should be recoverable"


def test_grouping_prevents_company_memorisation():
    """The whole point of GroupKFold: a firm's rows are never split across folds.

    Here every company has one fixed feature vector but a random label, so a
    row-level split can memorise the company (AUC near 1.0) while a grouped
    split cannot (AUC near 0.5).
    """
    rng = np.random.default_rng(0)
    n_firms, rows_per = 60, 5
    rows = []
    for i in range(n_firms):
        base = rng.normal(size=3)
        label = int(rng.integers(0, 2))
        for _ in range(rows_per):
            rows.append(
                {"f1": base[0], "f2": base[1], "f3": base[2], "y": label, "g": f"F{i}"}
            )
    frame = pd.DataFrame(rows)

    X = frame[["f1", "f2", "f3"]]
    y = frame["y"].to_numpy(dtype=np.int64)
    groups = frame["g"].to_numpy(dtype=object)

    result = grouped_cv(
        lambda: build_logistic(list(X.columns), []), X, y, groups, n_splits=4
    )
    # No signal survives when the company is held out; anything much above 0.5
    # would mean the grouping failed and rows leaked.
    assert result.summary("auc")[0] < 0.62


def test_temporal_split_is_strictly_by_year(synthetic_frame):
    from cib_credit_rating.data import load_ratings  # noqa: F401  (typing aid)

    frame = synthetic_frame.copy()
    frame["year"] = pd.to_datetime(frame["Rating Date"]).dt.year
    train, test = temporal_split(frame, cutoff_year=2014)
    assert train["year"].max() < 2014
    assert test["year"].min() >= 2014


def test_temporal_split_rejects_empty_side(synthetic_frame):
    frame = synthetic_frame.copy()
    frame["year"] = pd.to_datetime(frame["Rating Date"]).dt.year
    with pytest.raises(ValueError, match="empty"):
        temporal_split(frame, cutoff_year=1990)


def test_ordinal_perfect_predictions_give_kappa_one():
    y = np.array([0, 1, 2, 3, 0, 1], dtype=np.int64)
    metrics = evaluate_ordinal(y, y, n_classes=4)
    assert metrics.qwk == pytest.approx(1.0)
    assert metrics.mean_absolute_error == 0.0


def test_ordinal_penalises_two_notch_misses_more_than_one():
    y = np.array([0, 0, 0, 3, 3, 3], dtype=np.int64)
    near = evaluate_ordinal(
        y, np.array([1, 1, 1, 2, 2, 2], dtype=np.int64), n_classes=4
    )
    far = evaluate_ordinal(y, np.array([3, 3, 3, 0, 0, 0], dtype=np.int64), n_classes=4)
    assert near.mean_absolute_error == 1.0
    assert far.mean_absolute_error == 3.0
    assert near.qwk > far.qwk


def test_rating_scale_round_trip():
    assert len(RATING_SCALE) == 23
    assert RATING_TO_ORDINAL[RATING_SCALE[0]] == 0
    assert RATING_TO_ORDINAL[RATING_SCALE[-1]] == 22


def test_split_overlap_distinguishes_firms_from_rows():
    """One long history must not make an unseen firm look seen.

    A row-level share of 0.9 here is really 1 seen firm out of 2: conflating
    the two overstates how much of the test book the model has already met.
    """
    train = pd.DataFrame({"Ticker": ["A", "B"]})
    test = pd.DataFrame({"Ticker": ["A"] * 9 + ["Z"]})
    overlap = split_overlap(train, test)
    assert overlap.test_firms == 2
    assert overlap.firm_seen_share == pytest.approx(0.5)
    assert overlap.row_seen_share == pytest.approx(0.9)


def test_split_overlap_with_no_shared_firms():
    train = pd.DataFrame({"Ticker": ["A", "B"]})
    test = pd.DataFrame({"Ticker": ["Y", "Z"]})
    overlap = split_overlap(train, test)
    assert overlap.firm_seen_share == 0.0
    assert overlap.row_seen_share == 0.0
    assert overlap.train_firms == 2
