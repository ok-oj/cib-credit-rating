"""Model definitions.

Two deliberately different baselines:

* logistic regression — the industry workhorse for credit scoring, because
  regulators require interpretable, monotonic-ish scorecards;
* gradient boosting — the accuracy benchmark, to show what is left on the table.

Both are pipelines so imputation and encoding are fitted inside each
cross-validation fold, never on the full matrix.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


def _split_columns(
    feature_names: list[str], categorical: list[str]
) -> tuple[list[str], list[str]]:
    numeric = [c for c in feature_names if c not in categorical]
    return numeric, list(categorical)


def build_logistic(
    feature_names: list[str], categorical: list[str], seed: int = 0
) -> Pipeline:
    """Scaled, one-hot encoded logistic regression."""
    numeric, cats = _split_columns(feature_names, categorical)
    pre = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                cats,
            ),
        ],
        remainder="drop",
    )
    model = LogisticRegression(max_iter=3000, C=1.0, random_state=seed)
    return Pipeline([("pre", pre), ("clf", model)])


def build_gbm(
    feature_names: list[str], categorical: list[str], seed: int = 0
) -> Pipeline:
    """Histogram gradient boosting with native categorical support.

    ``min_samples_leaf`` is deliberately large for a 7.8k-row table; smaller
    leaves memorise individual firm-years rather than learning the signal.
    """
    numeric, cats = _split_columns(feature_names, categorical)
    pre = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), numeric),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        (
                            "ordinal",
                            OrdinalEncoder(
                                handle_unknown="use_encoded_value", unknown_value=-1
                            ),
                        ),
                    ]
                ),
                cats,
            ),
        ],
        remainder="drop",
    )
    cat_indices = list(range(len(numeric), len(numeric) + len(cats)))
    model = HistGradientBoostingClassifier(
        max_iter=400,
        learning_rate=0.06,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        l2_regularization=1.0,
        categorical_features=cat_indices or None,
        random_state=seed,
    )
    return Pipeline([("pre", pre), ("clf", model)])


MODEL_BUILDERS = {
    "logistic": build_logistic,
    "gbm": build_gbm,
}
