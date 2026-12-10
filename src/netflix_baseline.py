"""Step 1 of the proposal: rebuild the CS 210 Netflix pipeline correctly.

Outputs (results/):
  netflix_*            main baseline, customer_id dropped
  netflix_with_id_*    CS 210 mistake reproduced: customer_id one-hot encoded
  netflix_synthetic_checks.json   evidence the data is generated
  figures/netflix_*.png
"""
import json
import sqlite3

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from config import DB_PATH, FIG_DIR, RANDOM_STATE, RAW_DIR, RESULTS_DIR
from evaluate import run_experiment, summarize_cv

RAW = RAW_DIR / "netflix" / "netflix_customer_churn.csv"


def load() -> pd.DataFrame:
    df = pd.read_csv(RAW)
    df = df.drop_duplicates("customer_id")
    # store in SQLite alongside the other datasets (proposal step 2)
    with sqlite3.connect(DB_PATH) as con:
        df.to_sql("netflix_customers", con, if_exists="replace", index=False)
    return df


def synthetic_checks(df: pd.DataFrame) -> dict:
    """Signs that the dataset was generated rather than logged."""
    implied = df.watch_hours / (df.last_login_days + 1)
    exact = np.isclose(implied.round(2), df.avg_watch_time_per_day, atol=0.011)
    fee_per_plan = df.groupby("subscription_type").monthly_fee.nunique().to_dict()
    uniform = {c: float(df[c].value_counts(normalize=True).std())
               for c in ["region", "device", "gender", "payment_method", "favorite_genre"]}
    checks = {
        "churn_rate": float(df.churned.mean()),
        "n_missing_cells": int(df.isna().sum().sum()),
        "avg_watch_time_equals_watch_hours_over_last_login_plus_1_share": float(exact.mean()),
        "distinct_fees_per_plan": fee_per_plan,
        "category_share_std (near 0 = suspiciously uniform)": uniform,
        "last_login_days_range": [int(df.last_login_days.min()), int(df.last_login_days.max())],
        "age_range": [int(df.age.min()), int(df.age.max())],
    }
    (RESULTS_DIR / "netflix_synthetic_checks.json").write_text(json.dumps(checks, indent=2))
    return checks


def cs210_with_id(df: pd.DataFrame) -> pd.Series:
    """Reproduce the CS 210 mistake: customer_id one-hot encoded as a feature."""
    def rf_pipe(X):
        cat = X.select_dtypes(exclude="number").columns.tolist()
        return Pipeline([
            ("prep", ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat)],
                                       remainder="passthrough")),
            ("rf", RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=RANDOM_STATE)),
        ])

    X = df.drop(columns="churned")
    X_no_id = X.drop(columns="customer_id")
    skf = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    with_id = cross_val_score(rf_pipe(X), X, df.churned, cv=skf, scoring="accuracy")
    without = cross_val_score(rf_pipe(X_no_id), X_no_id, df.churned, cv=skf, scoring="accuracy")
    out = pd.DataFrame({"fold": range(5), "rf_acc_with_id": with_id, "rf_acc_without_id": without})
    out.to_csv(RESULTS_DIR / "netflix_with_id_vs_without.csv", index=False)
    return out.mean()


def plots(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col in zip(axes, ["watch_hours", "last_login_days", "avg_watch_time_per_day"]):
        sns.kdeplot(data=df, x=col, hue="churned", common_norm=False, fill=True, ax=ax, clip=(0, None))
        ax.set_title(f"{col} by churn")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "netflix_engagement_by_churn.png", dpi=150)
    plt.close(fig)

    cats = ["subscription_type", "payment_method", "device", "region"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharey=True)
    for ax, col in zip(axes, cats):
        r = df.groupby(col).churned.mean().sort_values()
        r.plot.barh(ax=ax, color="#4c72b0")
        ax.axvline(df.churned.mean(), ls="--", c="grey")
        ax.set_title(f"churn rate by {col}")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "netflix_churn_rate_by_category.png", dpi=150)
    plt.close(fig)


def main():
    df = load()
    print("Synthetic checks:", json.dumps(synthetic_checks(df), indent=2))
    print("CS 210 replication (RF accuracy):\n", cs210_with_id(df))
    plots(df)

    X = df.drop(columns=["customer_id", "churned"])
    res = run_experiment(X, df.churned, "netflix")
    # Same thing without the derived column, to show it isn't carrying the result alone
    run_experiment(X.drop(columns="avg_watch_time_per_day"), df.churned, "netflix_no_derived",
                   importance_models=())
    print(summarize_cv(res["cv"]).to_string())
    print(res["importance"].groupby("model").head(6).to_string(index=False))


if __name__ == "__main__":
    main()
