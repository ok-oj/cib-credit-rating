"""One-off diagnostics: obligor overlap in the temporal split, ordinal degeneracy."""

import numpy as np
from sklearn.model_selection import GroupKFold

from cib_credit_rating.data import BUCKETS, feature_matrix, load_ratings
from cib_credit_rating.evaluate import temporal_split
from cib_credit_rating.model import build_gbm

rf = load_ratings()
df = rf.frame
train, test = temporal_split(df, 2015)
tr_firms = set(train["Ticker"])
te_firms = set(test["Ticker"])
seen = te_firms.intersection(tr_firms)
print(f"temporal: {len(tr_firms)} train firms, {len(te_firms)} test firms")
print(
    f"  test firms already seen in train: {len(seen)}/{len(te_firms)} = "
    f"{len(seen) / len(te_firms):.1%}"
)
print(
    f"  test ROWS belonging to seen firms: {test['Ticker'].isin(tr_firms).mean():.1%}"
)

frame = df.copy()
frame["bucket_ordinal"] = frame["bucket"].map({b: i for i, b in enumerate(BUCKETS)})
X, cats = feature_matrix(frame)
y = frame["bucket_ordinal"].to_numpy()
groups = frame["Ticker"].to_numpy(object)

predictions = []
for tr_idx, te_idx in GroupKFold(n_splits=5).split(X, y, groups):
    model = build_gbm(list(X.columns), cats).fit(X.iloc[tr_idx], y[tr_idx])
    predictions.append(model.predict(X.iloc[te_idx]).astype(int))
preds = np.concatenate(predictions)

print("\nordinal GBM prediction distribution (out-of-fold):")
for i, bucket in enumerate(BUCKETS):
    print(
        f"  {bucket:6s} true {np.mean(y == i):.3f}  predicted {np.mean(preds == i):.3f}"
    )
print("\nactual bucket shares in full sample:")
print(df["bucket"].value_counts(normalize=True).round(3).to_string())
