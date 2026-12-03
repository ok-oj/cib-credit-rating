"""Tests for dataset loading, cleaning and label mapping."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cib_credit_rating.data import (
    BUCKETS,
    INVESTMENT_GRADE_MAX_ORDINAL,
    RATING_SCALE,
    RATING_TO_ORDINAL,
    DataError,
    bucketed_rating,
    feature_matrix,
    load_ratings,
)


def test_scale_is_ordered_best_to_worst():
    assert RATING_SCALE[0] == "AAA"
    assert RATING_SCALE[-1] == "D"
    assert RATING_TO_ORDINAL["AAA"] < RATING_TO_ORDINAL["BBB-"] < RATING_TO_ORDINAL["D"]


def test_investment_grade_boundary():
    # BBB- is the lowest investment-grade grade; BB+ is the first high yield.
    assert RATING_TO_ORDINAL["BBB-"] == INVESTMENT_GRADE_MAX_ORDINAL
    assert bucketed_rating(RATING_TO_ORDINAL["BBB-"]) == "IG"
    assert bucketed_rating(RATING_TO_ORDINAL["BB+"]) == "BB"


def test_buckets_cover_every_grade():
    labels = {bucketed_rating(i) for i in range(len(RATING_SCALE))}
    assert labels == set(BUCKETS)


def test_load_adds_derived_columns(synthetic_csv):
    rf = load_ratings(synthetic_csv)
    for col in ("rating_ordinal", "is_investment_grade", "bucket", "year"):
        assert col in rf.frame.columns
    assert rf.frame["year"].between(2010, 2016).all()


def test_derived_binary_label_matches_published_column(synthetic_csv):
    rf = load_ratings(synthetic_csv)
    published = rf.frame["Binary Rating"].astype(int)
    assert (rf.frame["is_investment_grade"] == published).all()


def test_duplicates_are_dropped(synthetic_frame, tmp_path):
    doubled = pd.concat([synthetic_frame, synthetic_frame], ignore_index=True)
    path = tmp_path / "dupes.csv"
    doubled.to_csv(path, index=False)
    rf = load_ratings(path)
    assert rf.n_rows == len(synthetic_frame)
    assert rf.n_rows_dropped_duplicates == len(synthetic_frame)


def test_missing_file_raises_actionable_error(tmp_path):
    with pytest.raises(DataError, match="fetch_data"):
        load_ratings(tmp_path / "absent.csv")


def test_unknown_grade_is_rejected(synthetic_frame, tmp_path):
    broken = synthetic_frame.copy()
    broken.loc[0, "Rating"] = "AAA+"
    path = tmp_path / "broken.csv"
    broken.to_csv(path, index=False)
    with pytest.raises(DataError, match="unknown rating grades"):
        load_ratings(path)


def test_missing_column_is_rejected(synthetic_frame, tmp_path):
    broken = synthetic_frame.drop(columns=["Current Ratio"])
    path = tmp_path / "nocol.csv"
    broken.to_csv(path, index=False)
    with pytest.raises(DataError, match="missing expected columns"):
        load_ratings(path)


def test_infinities_become_missing(synthetic_frame, tmp_path):
    dirty = synthetic_frame.copy()
    dirty.loc[0, "Current Ratio"] = np.inf
    path = tmp_path / "inf.csv"
    dirty.to_csv(path, index=False)
    rf = load_ratings(path)
    assert pd.isna(rf.frame["Current Ratio"].iloc[0])


def test_feature_matrix_shape(synthetic_csv):
    rf = load_ratings(synthetic_csv)
    X, cats = feature_matrix(rf.frame)
    assert cats == ["Sector"]
    assert "Sector" in X.columns
    assert len(X.columns) == 17
    assert len(X) == len(rf.frame)
