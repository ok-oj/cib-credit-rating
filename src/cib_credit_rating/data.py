"""Data loading and cleaning for the corporate credit rating dataset.

Source: Kaggle "Corporate Credit Rating with Financial Ratios"
(kirtandelwadia). 7,805 agency ratings of 678 US listed companies,
2010-2016, on the S&P 23-grade scale.

Domain note: in corporate & institutional banking this is the *obligor
rating* problem — a credit analyst maps an obligor's financial statements to
an internal grade. The dataset records what rating agencies published, so it
is a mapping problem, not a forecast: the ratios are from the same period as
the grade.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# S&P long-term issuer scale, best to worst. CC+ is not a standard S&P grade
# but appears once in this dataset; it is placed where the data implies.
RATING_SCALE: tuple[str, ...] = (
    "AAA",
    "AA+",
    "AA",
    "AA-",
    "A+",
    "A",
    "A-",
    "BBB+",
    "BBB",
    "BBB-",
    "BB+",
    "BB",
    "BB-",
    "B+",
    "B",
    "B-",
    "CCC+",
    "CCC",
    "CCC-",
    "CC+",
    "CC",
    "C",
    "D",
)

RATING_TO_ORDINAL: dict[str, int] = {g: i for i, g in enumerate(RATING_SCALE)}

# Investment grade ends at BBB- (index 9).
INVESTMENT_GRADE_MAX_ORDINAL = RATING_TO_ORDINAL["BBB-"]

# Coarse buckets used by the ordinal task. Four buckets keep enough rows per
# class to score quadratic weighted kappa meaningfully.
BUCKETS: tuple[str, ...] = ("IG", "BB", "B", "CCC-D")

RATIO_COLUMNS: tuple[str, ...] = (
    "Current Ratio",
    "Long-term Debt / Capital",
    "Debt/Equity Ratio",
    "Gross Margin",
    "Operating Margin",
    "EBIT Margin",
    "EBITDA Margin",
    "Pre-Tax Profit Margin",
    "Net Profit Margin",
    "Asset Turnover",
    "ROE - Return On Equity",
    "Return On Tangible Equity",
    "ROA - Return On Assets",
    "ROI - Return On Investment",
    "Operating Cash Flow Per Share",
    "Free Cash Flow Per Share",
)

CATEGORICAL_COLUMNS: tuple[str, ...] = ("Sector",)

KEY_COLUMNS: tuple[str, ...] = ("Ticker", "Rating Date")

DEFAULT_DATA_FILE = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "raw"
    / "corporateCreditRatingWithFinancialRatios.csv"
)


class DataError(RuntimeError):
    """Raised when the dataset is missing or malformed."""


@dataclass(frozen=True)
class RatingFrame:
    """Cleaned dataset plus the metadata the CLI reports."""

    frame: pd.DataFrame
    n_rows_dropped_duplicates: int
    agencies: tuple[str, ...]

    @property
    def n_rows(self) -> int:
        return len(self.frame)

    @property
    def n_companies(self) -> int:
        return int(self.frame["Ticker"].nunique())


def bucketed_rating(ordinal: int) -> str:
    """Map a 0-22 S&P ordinal onto one of the four coarse buckets."""
    if ordinal <= INVESTMENT_GRADE_MAX_ORDINAL:
        return "IG"
    if ordinal <= RATING_TO_ORDINAL["BB-"]:
        return "BB"
    if ordinal <= RATING_TO_ORDINAL["B-"]:
        return "B"
    return "CCC-D"


def load_ratings(path: Path | None = None) -> RatingFrame:
    """Load and validate the raw CSV.

    Cleaning is deliberately minimal: the file has no missing values, so the
    work is parsing dates, mapping grades to an ordinal scale, and removing
    exact duplicate (ticker, date) rows.
    """
    path = Path(path) if path is not None else DEFAULT_DATA_FILE
    if not path.exists():
        raise DataError(
            f"dataset not found at {path}\n"
            "run: uv run python -m cib_credit_rating.fetch_data"
        )

    raw = pd.read_csv(path)

    required = {"Ticker", "Rating", "Rating Date", "Binary Rating", *RATIO_COLUMNS}
    missing = required.difference(raw.columns)
    if missing:
        raise DataError(f"missing expected columns: {sorted(missing)}")

    unknown = set(raw["Rating"].unique()).difference(RATING_TO_ORDINAL)
    if unknown:
        raise DataError(f"unknown rating grades: {sorted(unknown)}")

    df = raw.copy()
    df["Rating Date"] = pd.to_datetime(df["Rating Date"], errors="coerce")
    if df["Rating Date"].isna().any():
        raise DataError("unparseable values in 'Rating Date'")

    before = len(df)
    df = df.drop_duplicates(subset=["Ticker", "Rating Date"], keep="first")
    dropped = before - len(df)

    # Infinities appear when a ratio's denominator is zero; treat as missing
    # and let the imputer inside the pipeline handle them.
    df[list(RATIO_COLUMNS)] = (
        df[list(RATIO_COLUMNS)].astype(float).replace([np.inf, -np.inf], np.nan)
    )

    df["rating_ordinal"] = df["Rating"].map(RATING_TO_ORDINAL).astype(int)
    df["is_investment_grade"] = (
        df["rating_ordinal"] <= INVESTMENT_GRADE_MAX_ORDINAL
    ).astype(int)
    df["bucket"] = df["rating_ordinal"].map(bucketed_rating)
    df["year"] = df["Rating Date"].dt.year.astype(int)

    # The published Binary Rating must agree with our own mapping; if it does
    # not, the scale order above is wrong and every downstream metric is void.
    disagreement = int(
        (df["is_investment_grade"] != df["Binary Rating"].astype(int)).sum()
    )
    if disagreement:
        raise DataError(
            f"'Binary Rating' disagrees with the rating scale on {disagreement} rows"
        )

    return RatingFrame(
        frame=df.reset_index(drop=True),
        n_rows_dropped_duplicates=dropped,
        agencies=tuple(sorted(df["Rating Agency"].unique().tolist())),
    )


def feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Return (features, categorical column names) for modelling."""
    columns = [*RATIO_COLUMNS, *CATEGORICAL_COLUMNS]
    X = df[list(columns)].copy()
    X[list(CATEGORICAL_COLUMNS)] = X[list(CATEGORICAL_COLUMNS)].astype(str)
    return X, list(CATEGORICAL_COLUMNS)
