"""What the gradient-boosting model actually leans on (holdout permutation importance)."""

import numpy as np
from sklearn.inspection import permutation_importance

from cib_credit_rating.data import feature_matrix, load_ratings
from cib_credit_rating.evaluate import temporal_split
from cib_credit_rating.model import build_gbm

rf = load_ratings()
train, test = temporal_split(rf.frame, 2015)
X_tr, cats = feature_matrix(train)
X_te, _ = feature_matrix(test)
y_tr = train["is_investment_grade"].to_numpy(dtype=np.int64)
y_te = test["is_investment_grade"].to_numpy(dtype=np.int64)

model = build_gbm(list(X_tr.columns), cats, seed=0).fit(X_tr, y_tr)
result = permutation_importance(
    model, X_te, y_te, n_repeats=10, random_state=0, scoring="roc_auc"
)

order = np.argsort(result.importances_mean)[::-1]
print("holdout permutation importance (AUC drop when shuffled):")
for i in order:
    print(
        f"  {X_te.columns[i]:32s} {result.importances_mean[i]:+.4f} +/-{result.importances_std[i]:.4f}"
    )
