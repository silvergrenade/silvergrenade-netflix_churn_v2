"""Significance tests and cross-dataset summary, from the saved per-fold CV scores.

Outputs:
  results/significance_models.csv    best model vs each other model, per dataset
  results/significance_ablation.csv  KKBox: members -> +transactions -> +logs, per model
  results/summary_by_dataset.csv     best model per dataset vs the majority baseline
"""
import json

import pandas as pd

from config import RESULTS_DIR
from evaluate import corrected_ttest

DATASETS = ["netflix", "telco", "kkbox_A_all", "kkbox_B_all"]
ABLATION = [("kkbox_A_mem", "kkbox_A_mem_tx"), ("kkbox_A_mem_tx", "kkbox_A_all")]
MODELS = ["logreg", "random_forest", "gradient_boosting"]
METRICS = ["roc_auc", "pr_auc"]


def load(name: str) -> pd.DataFrame | None:
    p = RESULTS_DIR / f"{name}_cv.csv"
    return pd.read_csv(p) if p.exists() else None


def folds(cv: pd.DataFrame, model: str, metric: str) -> pd.Series:
    return cv[cv.model == model].sort_values("fold")[metric].to_numpy()


def model_tests() -> pd.DataFrame:
    rows = []
    for ds in DATASETS:
        cv = load(ds)
        if cv is None:
            continue
        for metric in METRICS:
            means = cv[cv.model.isin(MODELS)].groupby("model")[metric].mean()
            best = means.idxmax()
            for other in MODELS:
                if other == best:
                    continue
                diff, p = corrected_ttest(folds(cv, best, metric), folds(cv, other, metric))
                rows.append({"dataset": ds, "metric": metric, "best": best, "vs": other,
                             "best_mean": round(means[best], 4), "other_mean": round(means[other], 4),
                             "diff": round(diff, 4), "p_value": round(p, 4), "significant_0.05": p < 0.05})
    return pd.DataFrame(rows)


def ablation_tests() -> pd.DataFrame:
    rows = []
    for small, big in ABLATION:
        a, b = load(small), load(big)
        if a is None or b is None:
            continue
        for model in MODELS:
            for metric in METRICS:
                diff, p = corrected_ttest(folds(b, model, metric), folds(a, model, metric))
                rows.append({"from": small, "to": big, "model": model, "metric": metric,
                             "from_mean": round(folds(a, model, metric).mean(), 4),
                             "to_mean": round(folds(b, model, metric).mean(), 4),
                             "gain": round(diff, 4), "p_value": round(p, 4), "significant_0.05": p < 0.05})
    return pd.DataFrame(rows)


def summary() -> pd.DataFrame:
    rows = []
    for ds in DATASETS:
        cv = load(ds)
        if cv is None:
            continue
        m = cv.groupby("model")[["roc_auc", "pr_auc", "f1", "recall", "precision"]].mean()
        best = m.loc[MODELS, "roc_auc"].idxmax()
        churn = json.loads((RESULTS_DIR / f"{ds}_meta.json").read_text())["churn_rate"]
        rows.append({"dataset": ds, "churn_rate": round(churn, 3), "best_model": best,
                     **{f"best_{k}": round(v, 3) for k, v in m.loc[best].items()},
                     "pr_auc_lift_over_baseline": round(m.loc[best, "pr_auc"] / churn, 2)})
    return pd.DataFrame(rows)


def main():
    for name, df in [("significance_models", model_tests()), ("significance_ablation", ablation_tests()),
                     ("summary_by_dataset", summary())]:
        df.to_csv(RESULTS_DIR / f"{name}.csv", index=False)
        print(f"\n== {name}\n{df.to_string(index=False) if len(df) else '(no results yet)'}")


if __name__ == "__main__":
    main()
