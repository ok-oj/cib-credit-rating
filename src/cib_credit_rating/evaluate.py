"""Evaluation: metrics, grouped cross-validation, temporal holdout.

Two protocols are reported because they answer different questions:

* grouped CV (by ticker) — "can the model grade an obligor it has never seen?"
* temporal holdout — "would it have worked on next year's book?"
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    cohen_kappa_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

type FeatureMatrix = pd.DataFrame
type Labels = NDArray[np.int64]
type Scores = NDArray[np.float64]


@dataclass(frozen=True)
class BinaryMetrics:
    auc: float
    pr_auc: float
    brier: float
    f1: float
    precision: float
    recall: float
    n: int
    positives: int

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class CVResult:
    """Per-fold metrics plus out-of-fold predictions for curve plots."""

    metrics: list[BinaryMetrics] = field(default_factory=list)
    oof_scores: Scores | None = None
    oof_labels: Labels | None = None

    def summary(self, name: str) -> tuple[float, float]:
        values = np.array([getattr(m, name) for m in self.metrics], dtype=float)
        return float(values.mean()), float(values.std())

    def as_dict(self) -> dict[str, object]:
        return {
            "folds": [m.as_dict() for m in self.metrics],
            "mean": {
                k: self.summary(k)[0]
                for k in ("auc", "pr_auc", "brier", "f1", "precision", "recall")
            },
            "std": {
                k: self.summary(k)[1]
                for k in ("auc", "pr_auc", "brier", "f1", "precision", "recall")
            },
        }


def evaluate_binary(model: Pipeline, X: FeatureMatrix, y: Labels) -> BinaryMetrics:
    """Score a fitted binary classifier at the default 0.5 threshold."""
    scores = model.predict_proba(X)[:, 1]
    preds = (scores >= 0.5).astype(int)
    return BinaryMetrics(
        auc=float(roc_auc_score(y, scores)),
        pr_auc=float(average_precision_score(y, scores)),
        brier=float(brier_score_loss(y, scores)),
        f1=float(f1_score(y, preds)),
        precision=float(precision_score(y, preds, zero_division=0)),
        recall=float(recall_score(y, preds, zero_division=0)),
        n=int(len(y)),
        positives=int(np.sum(y)),
    )


def grouped_cv(
    model_factory: Callable[[], Pipeline],
    X: FeatureMatrix,
    y: Labels,
    groups: NDArray[np.object_],
    n_splits: int = 5,
) -> CVResult:
    """Cross-validate with folds split by obligor.

    Splitting rows at random would put the same company in train and test,
    which inflates every metric. Grouping by ticker is the honest protocol.
    """
    if len(np.unique(groups)) < n_splits:
        raise ValueError(
            f"need at least {n_splits} distinct obligors, got {len(np.unique(groups))}"
        )

    oof = np.full(len(y), np.nan, dtype=float)
    result = CVResult()
    splitter = GroupKFold(n_splits=n_splits)

    for train_idx, test_idx in splitter.split(X, y, groups):
        model = model_factory()
        model.fit(X.iloc[train_idx], y[train_idx])
        fold_scores = model.predict_proba(X.iloc[test_idx])[:, 1]
        oof[test_idx] = fold_scores
        result.metrics.append(evaluate_binary(model, X.iloc[test_idx], y[test_idx]))

    if np.isnan(oof).any():  # pragma: no cover - GroupKFold covers every row
        raise RuntimeError("out-of-fold predictions are incomplete")

    result.oof_scores = oof
    result.oof_labels = y
    return result


def temporal_split(
    frame: pd.DataFrame, cutoff_year: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on years < cutoff, test on years >= cutoff."""
    train = frame[frame["year"] < cutoff_year]
    test = frame[frame["year"] >= cutoff_year]
    if train.empty or test.empty:
        raise ValueError(f"cutoff {cutoff_year} leaves an empty train or test set")
    return cast("pd.DataFrame", train), cast("pd.DataFrame", test)


@dataclass(frozen=True)
class SplitOverlap:
    """How much of the test set's entity identity was visible in training."""

    train_firms: int
    test_firms: int
    firm_seen_share: float
    row_seen_share: float


def split_overlap(
    train: pd.DataFrame, test: pd.DataFrame, entity: str = "Ticker"
) -> SplitOverlap:
    """Measure entity overlap between two splits.

    The two shares are different quantities and must not be conflated: a
    handful of long histories in the training set can give a high row share
    while most *firms* in the test set are genuinely new. A temporal split
    holds out years, so both are usually high - which is exactly why the
    number has to be reported rather than assumed.
    """
    train_ids = set(train[entity].tolist())
    test_ids = test[entity]
    unique_test = test_ids.drop_duplicates()
    return SplitOverlap(
        train_firms=len(train_ids),
        test_firms=int(unique_test.size),
        firm_seen_share=float(unique_test.isin(train_ids).mean()),
        row_seen_share=float(test_ids.isin(train_ids).mean()),
    )


@dataclass(frozen=True)
class OrdinalMetrics:
    qwk: float
    exact_accuracy: float
    mean_absolute_error: float
    n: int

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def evaluate_ordinal(
    y_true: NDArray[np.int64], y_pred: NDArray[np.int64], n_classes: int
) -> OrdinalMetrics:
    """Score bucketed grades.

    Quadratic weighted kappa is the metric rating agencies are actually
    judged on: it penalises a two-notch miss far more than a one-notch miss,
    which plain accuracy ignores.
    """
    labels = list(range(n_classes))
    return OrdinalMetrics(
        qwk=float(
            cohen_kappa_score(y_true, y_pred, labels=labels, weights="quadratic")
        ),
        exact_accuracy=float(np.mean(y_true == y_pred)),
        mean_absolute_error=float(np.mean(np.abs(y_true - y_pred))),
        n=int(len(y_true)),
    )
