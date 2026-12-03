"""Tests for the model pipelines."""

from __future__ import annotations

import numpy as np
import pytest

from cib_credit_rating.data import feature_matrix
from cib_credit_rating.model import build_gbm, build_logistic


@pytest.fixture(scope="module")
def xy(synthetic_frame):
    X, cats = feature_matrix(synthetic_frame)
    y = synthetic_frame["is_investment_grade"].to_numpy(dtype=np.int64)
    return X, y, cats


def test_logistic_predicts_probabilities(xy):
    X, y, cats = xy
    model = build_logistic(list(X.columns), cats).fit(X, y)
    proba = model.predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_gbm_predicts_probabilities(xy):
    X, y, cats = xy
    model = build_gbm(list(X.columns), cats, seed=1).fit(X, y)
    proba = model.predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_missing_values_are_handled_inside_the_pipeline(xy):
    X, y, cats = xy
    gappy = X.copy()
    gappy.loc[gappy.index[:10], "Current Ratio"] = np.nan
    model = build_logistic(list(X.columns), cats).fit(gappy, y)
    assert model.predict(gappy).shape == (len(gappy),)


def test_unseen_category_does_not_break_encoding(xy):
    X, y, cats = xy
    model = build_gbm(list(X.columns), cats).fit(X, y)
    unseen = X.copy()
    unseen["Sector"] = "Never Seen Sector"
    # handle_unknown="use_encoded_value" must absorb it rather than raising.
    assert model.predict(unseen).shape == (len(unseen),)


def test_models_are_seeded(xy):
    X, y, cats = xy
    a = build_gbm(list(X.columns), cats, seed=7).fit(X, y).predict_proba(X)
    b = build_gbm(list(X.columns), cats, seed=7).fit(X, y).predict_proba(X)
    assert np.allclose(a, b)


def test_logistic_is_scaled_and_interpretable(xy):
    X, y, cats = xy
    model = build_logistic(list(X.columns), cats).fit(X, y)
    coefficients = model.named_steps["clf"].coef_
    assert (
        coefficients.shape[1] == model.named_steps["pre"].transform(X.head(3)).shape[1]
    )
