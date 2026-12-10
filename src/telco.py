"""IBM Telco Customer Churn: clean, store in SQLite, model with the shared protocol.

Expects the Kaggle CSV (WA_Fn-UseC_-Telco-Customer-Churn.csv, or any single .csv)
in <DATA_DIR>/raw/telco/.
"""
import sqlite3

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from config import DB_PATH, FIG_DIR, RAW_DIR, RESULTS_DIR
from evaluate import run_experiment, summarize_cv


def load() -> pd.DataFrame:
    files = sorted((RAW_DIR / "telco").glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"Put the Telco CSV in {RAW_DIR / 'telco'}")
    df = pd.read_csv(files[0])
    report = {"raw_rows": len(df), "duplicate_ids": int(df.customerID.duplicated().sum())}

    # TotalCharges is text with blanks for brand-new customers (tenure 0) -> 0 charges so far
    df["TotalCharges"] = pd.to_numeric(df.TotalCharges.astype(str).str.strip(), errors="coerce")
    report["blank_total_charges"] = int(df.TotalCharges.isna().sum())
    report["blank_total_charges_with_tenure_0"] = int((df.TotalCharges.isna() & (df.tenure == 0)).sum())
    df["TotalCharges"] = df.TotalCharges.fillna(0.0)

    df["churned"] = (df.Churn.str.strip().str.lower() == "yes").astype(int)
    df["SeniorCitizen"] = df.SeniorCitizen.map({0: "No", 1: "Yes"})
    # "No internet service" / "No phone service" are really "No" for the add-on itself
    for c in df.select_dtypes(exclude="number").columns:
        df[c] = df[c].replace({"No internet service": "No", "No phone service": "No"})
    df = df.drop_duplicates("customerID")

    with sqlite3.connect(DB_PATH) as con:
        df.to_sql("telco_customers", con, if_exists="replace", index=False)
    pd.Series(report).to_json(RESULTS_DIR / "telco_cleaning_report.json", indent=2)
    print("cleaning:", report)
    return df


def plots(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col in zip(axes, ["tenure", "MonthlyCharges", "TotalCharges"]):
        sns.kdeplot(data=df, x=col, hue="churned", common_norm=False, fill=True, ax=ax, clip=(0, None))
        ax.set_title(f"{col} by churn")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "telco_numeric_by_churn.png", dpi=150)
    plt.close(fig)

    cats = ["Contract", "PaymentMethod", "InternetService", "PaperlessBilling"]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4), sharey=False)
    for ax, col in zip(axes, cats):
        df.groupby(col).churned.mean().sort_values().plot.barh(ax=ax, color="#4c72b0")
        ax.axvline(df.churned.mean(), ls="--", c="grey")
        ax.set_title(f"churn rate by {col}")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "telco_churn_rate_by_category.png", dpi=150)
    plt.close(fig)


def main():
    df = load()
    plots(df)
    X = df.drop(columns=["customerID", "Churn", "churned"])
    res = run_experiment(X, df.churned, "telco")
    print(summarize_cv(res["cv"]).to_string())
    print(res["importance"].groupby("model").head(8).to_string(index=False))


if __name__ == "__main__":
    main()
