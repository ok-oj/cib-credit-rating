"""Synthetic fixture with the same schema as the Kaggle CSV.

Tests must run without the real dataset (it is not committed), so the fixture
generates a small panel with the same columns and a learnable signal: obligor
quality drives both the ratios and the published grade.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cib_credit_rating.data import RATING_SCALE, RATIO_COLUMNS, load_ratings

SECTORS = ("Utils", "Energy", "Tech", "BusEq", "Healthcare", "Finance")


def build_frame(
    n_companies: int = 40, rows_per: int = 6, seed: int = 0
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []

    for i in range(n_companies):
        ticker = f"T{i:03d}"
        # Company-level quality: persistent across years, drives the grade.
        quality = rng.normal(0.0, 1.0)
        sector = SECTORS[i % len(SECTORS)]

        for r in range(rows_per):
            year = 2010 + (r % 7)
            score = quality + rng.normal(0.0, 0.4)
            # Higher score -> better credit -> lower ordinal.
            ordinal = int(np.clip(round(11 - 3.0 * score), 0, len(RATING_SCALE) - 1))

            row: dict[str, object] = {
                "Rating Agency": "Synthetic Ratings",
                "Corporation": f"Company {i}",
                "Rating": RATING_SCALE[ordinal],
                "Rating Date": f"{year}-{(r % 12) + 1:02d}-{(r % 27) + 1:02d}",
                "CIK": 1000 + i,
                "Binary Rating": int(ordinal <= 9),
                "SIC Code": 2000 + i % 50,
                "Sector": sector,
                "Ticker": ticker,
            }
            for j, col in enumerate(RATIO_COLUMNS):
                # Ratios carry the signal plus noise; some are negative ratios.
                scale = rng.choice([1.0, 10.0, 0.5])
                row[col] = float(score * scale + rng.normal(0.0, 2.0) + j)
            rows.append(row)

    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def synthetic_frame() -> pd.DataFrame:
    """Cleaned frame with derived columns (rating_ordinal, year, bucket, ...)."""
    path = Path(tempfile.mkdtemp()) / "synthetic_ratings.csv"
    build_frame().to_csv(path, index=False)
    return load_ratings(path).frame


@pytest.fixture(scope="session")
def raw_frame() -> pd.DataFrame:
    """Raw frame exactly as the Kaggle CSV looks, before cleaning."""
    return build_frame()


@pytest.fixture(scope="session")
def synthetic_csv(tmp_path_factory: pytest.TempPathFactory) -> str:
    path = tmp_path_factory.mktemp("data") / "synthetic_ratings.csv"
    build_frame().to_csv(path, index=False)
    return str(path)
