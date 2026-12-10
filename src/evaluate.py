"""Shared modeling + evaluation so every dataset is judged the same way.

Protocol (from the proposal):
  * 80/20 stratified split -> held-out test set touched once per model.
  * Stratified 5-fold CV on the 80% for model comparison (per-fold scores kept
    so models can be compared with paired tests).
  * Metrics: ROC-AUC, PR-AUC, precision, recall, F1, log loss, accuracy.
  * Baseline: majority class (DummyClassifier).
  * Imbalance: class_weight="balanced" (or scale_pos_weight for boosting).
  * Feature importance: permutation importance on the test set, measured in
    ROC-AUC drop, so it is comparable across model types and datasets.
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             log_loss, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import N_FOLDS, RANDOM_STATE, RESULTS_DIR, TEST_SIZE

try:
    from lightgbm import LGBMClassifier
except ImportError:  # fall back to sklearn's histogram GBM
    LGBMClassifier = None


def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num = X.select_dtypes(include="number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    return ColumnTransformer([
        # add_indicator: a column that had gaps also gets a "was missing" 0/1 flag
        ("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                          ("scale", StandardScaler())]), num),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20))]), cat),
    ])


def make_models(y: pd.Series, large: bool = False) -> dict:
    """large=True (KKBox, ~10^6 rows): random forest capped at 100 trees, each grown on a 20%
    bootstrap sample (DECISIONS.md D11). Other models are identical."""
    pos_weight = float((y == 0).sum() / max((y == 1).sum(), 1))
    rf_args = (dict(n_estimators=100, max_samples=0.2, min_samples_leaf=20) if large
               else dict(n_estimators=300, min_samples_leaf=5))
    if LGBMClassifier is not None:
        gb = LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31,
                            subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                            scale_pos_weight=pos_weight, random_state=RANDOM_STATE,
                            verbose=-1, n_jobs=-1)
    else:
        gb = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05,
                                            class_weight="balanced", random_state=RANDOM_STATE)
    return {
        "majority": DummyClassifier(strategy="most_frequent"),
        "logreg": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(**rf_args, class_weight="balanced", n_jobs=-1,
                                                random_state=RANDOM_STATE),
        "gradient_boosting": gb,
    }


def _scores(y_true, proba) -> dict:
    pred = (proba >= 0.5).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, proba) if len(np.unique(y_true)) > 1 else np.nan,
        "pr_auc": average_precision_score(y_true, proba),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "log_loss": log_loss(y_true, np.clip(proba, 1e-6, 1 - 1e-6), labels=[0, 1]),
        "accuracy": accuracy_score(y_true, pred),
    }


def run_experiment(X: pd.DataFrame, y: pd.Series, name: str,
                   models: dict | None = None, importance_models=("random_forest", "gradient_boosting"),
                   n_repeats: int = 5, large: bool = False,
                   importance_sample: int | None = None) -> dict:
    """Fit every model with CV + held-out test. Saves results/<name>_*.csv and returns them.

    Splits depend only on y and RANDOM_STATE, so runs on the same rows with different feature
    sets (the ablation) use identical folds and can be compared fold by fold.
    importance_sample: compute permutation importance on this many test rows (speed).
    """
    y = y.astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE, stratify=y,
                                              random_state=RANDOM_STATE)
    models = models or make_models(y_tr, large=large)
    if importance_sample and importance_sample < len(X_te):
        _, X_imp, _, y_imp = train_test_split(X_te, y_te, test_size=importance_sample,
                                              stratify=y_te, random_state=RANDOM_STATE)
    else:
        X_imp, y_imp = X_te, y_te
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    cv_rows, test_rows, importances = [], [], []
    for mname, est in models.items():
        pipe = Pipeline([("prep", make_preprocessor(X)), ("model", est)])
        for fold, (a, b) in enumerate(skf.split(X_tr, y_tr)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pipe.fit(X_tr.iloc[a], y_tr.iloc[a])
                proba = pipe.predict_proba(X_tr.iloc[b])[:, 1]
            cv_rows.append({"dataset": name, "model": mname, "fold": fold, **_scores(y_tr.iloc[b], proba)})

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipe.fit(X_tr, y_tr)
            proba = pipe.predict_proba(X_te)[:, 1]
        test_rows.append({"dataset": name, "model": mname, **_scores(y_te, proba)})

        if mname in importance_models:
            pi = permutation_importance(pipe, X_imp, y_imp, scoring="roc_auc", n_repeats=n_repeats,
                                        random_state=RANDOM_STATE, n_jobs=1 if large else -1)
            importances.append(pd.DataFrame({"dataset": name, "model": mname, "feature": X.columns,
                                             "importance_mean": pi.importances_mean,
                                             "importance_std": pi.importances_std}))
        print(f"  [{name}] {mname:<18} test ROC-AUC={test_rows[-1]['roc_auc']:.3f}  F1={test_rows[-1]['f1']:.3f}")

    cv = pd.DataFrame(cv_rows)
    test = pd.DataFrame(test_rows)
    imp = (pd.concat(importances).sort_values(["model", "importance_mean"], ascending=[True, False])
           if importances else pd.DataFrame())
    cv.to_csv(RESULTS_DIR / f"{name}_cv.csv", index=False)
    test.to_csv(RESULTS_DIR / f"{name}_test.csv", index=False)
    if not imp.empty:
        imp.to_csv(RESULTS_DIR / f"{name}_importance.csv", index=False)
    meta = {"n_rows": int(len(X)), "n_features": int(X.shape[1]), "churn_rate": float(y.mean())}
    (RESULTS_DIR / f"{name}_meta.json").write_text(json.dumps(meta, indent=2))
    return {"cv": cv, "test": test, "importance": imp, "meta": meta}


def corrected_ttest(a, b, test_frac: float = 1 / N_FOLDS) -> tuple[float, float]:
    """Nadeau & Bengio (2003) corrected resampled t-test for two models scored on the same CV folds.

    A plain paired t-test treats folds as independent, but their training sets overlap, so it
    is overconfident. The correction inflates the variance by (1/k + n_test/n_train).
    Returns (mean difference a - b, two-sided p-value).
    """
    from scipy import stats
    d = np.asarray(a, float) - np.asarray(b, float)
    k = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return float(d.mean()), (1.0 if d.mean() == 0 else 0.0)
    t = d.mean() / np.sqrt((1 / k + test_frac / (1 - test_frac)) * var)
    return float(d.mean()), float(2 * stats.t.sf(abs(t), df=k - 1))


def summarize_cv(cv: pd.DataFrame) -> pd.DataFrame:
    metrics = ["roc_auc", "pr_auc", "f1", "precision", "recall", "log_loss", "accuracy"]
    g = cv.groupby(["dataset", "model"])[metrics]
    return g.mean().round(3).astype(str) + " ± " + g.std().round(3).astype(str)
