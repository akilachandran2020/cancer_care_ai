"""
Feature importance for the two deployed models: the tuned random forest (cost) and the LightGBM classifier (CHE flag).

Method: mean absolute tree-SHAP value per feature across all 2025 episodes (the same basis as Figure 10 of the report).
  * cost model  -> contribution to ln(OOPE + 1)   (log units)
  * CHE model   -> contribution to the log-odds of CHE
Also writes a second column: permutation importance on the held-out FSU test part (80/20 split, seed 42),
for reference, using models refitted on the training part only so the test part is truly unseen.

Run from the repository root, after src/11_final_models.py has written models/companion_models.joblib:

    python src/17_feature_importance.py

Output: outputs/feature_importance.csv  (also printed to the screen)
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import OUTPUTS, MODELS, SEED, PRIMARY  # noqa: E402
from db import load_episodes  # noqa: E402

bundle = joblib.load(MODELS / "companion_models.joblib")
feats = bundle["feats"]
df = load_episodes(PRIMARY).dropna(subset=["log_oop", "annual_consumption"]).reset_index(drop=True)
X, y_cost, y_che = df[feats], df["log_oop"].to_numpy(), df["che"].to_numpy()


def mean_abs_shap(model, X):
    """Mean |SHAP| per feature for a fitted tree model (random forest or LightGBM); handles sklearn/shap version differences."""
    est = model
    if hasattr(model, "steps"):            # pipeline: explain the last step on transformed data
        Xt = model[:-1].transform(X)
        est = model[-1]
        names = list(getattr(model[:-1], "get_feature_names_out", lambda: feats)())
    else:
        Xt, names = X, list(X.columns)
    sv = shap.TreeExplainer(est).shap_values(Xt)
    if isinstance(sv, list):                # older shap: one array per class -> take the positive class
        sv = sv[-1]
    sv = np.asarray(sv)
    if sv.ndim == 3:                        # newer shap: (n, features, classes)
        sv = sv[:, :, -1]
    return pd.Series(np.abs(sv).mean(axis=0), index=names)


cost_shap = mean_abs_shap(bundle["cost_model"], X)
che_shap = mean_abs_shap(bundle["che_model"], X)

# permutation importance on the held-out FSU test part, with models refitted on the training part only
tr, te = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED).split(df, groups=df["psu"]))
cost_tr = clone(bundle["cost_model"]).fit(X.iloc[tr], y_cost[tr])
che_tr = clone(bundle["che_model"]).fit(X.iloc[tr], y_che[tr])
perm_cost = permutation_importance(cost_tr, X.iloc[te], y_cost[te], n_repeats=20, random_state=SEED,
                                   scoring="neg_mean_absolute_error")
perm_che = permutation_importance(che_tr, X.iloc[te], y_che[te], n_repeats=20, random_state=SEED, scoring="roc_auc")

out = pd.DataFrame({
    "cost_mean_abs_shap_log_units": cost_shap.reindex(feats),
    "cost_perm_importance_MAE_increase": pd.Series(perm_cost.importances_mean, index=feats),
    "che_mean_abs_shap_log_odds": che_shap.reindex(feats),
    "che_perm_importance_AUC_drop": pd.Series(perm_che.importances_mean, index=feats),
}).sort_values("cost_mean_abs_shap_log_units", ascending=False).round(4)
out.index.name = "feature"
out.to_csv(OUTPUTS / "feature_importance.csv")
print(f"cost model: {bundle['cost_model_name']}   CHE model: {bundle['che_model_name']}   n = {len(df)}")
print(out.to_string())
print("\nWritten to", OUTPUTS / "feature_importance.csv")
