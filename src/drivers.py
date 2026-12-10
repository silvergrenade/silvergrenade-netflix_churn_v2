"""Cross-dataset churn drivers: common feature map + grouped permutation importance.

Each dataset's columns are mapped to shared concepts (CONCEPTS). For each concept we shuffle
ALL of its columns together on the test set and measure the drop in ROC-AUC. Shuffling columns
one at a time undercounts concepts made of correlated columns (e.g. Telco tenure and
TotalCharges): each looks unimportant because the model falls back on the other.

Models: LightGBM and random forest (large-data settings for KKBox), refit on the same 80% train
split as evaluate.run_experiment; drops averaged over both models x 5 shuffles.

Outputs: results/driver_concepts.csv, results/figures/driver_concepts.png
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from config import FIG_DIR, PROCESSED_DIR, RANDOM_STATE, RAW_DIR, RESULTS_DIR, TEST_SIZE
from evaluate import make_models, make_preprocessor

CONCEPT_ORDER = ["Commitment & billing", "Recency", "Engagement", "Tenure", "Price & spend",
                 "Plan & services", "Demographics", "Other"]

CONCEPTS = {
    "Netflix (synthetic)": {
        "Engagement": ["watch_hours", "avg_watch_time_per_day"],
        "Recency": ["last_login_days"],
        "Price & spend": ["monthly_fee"],
        "Commitment & billing": ["payment_method"],
        "Plan & services": ["subscription_type", "number_of_profiles"],
        "Demographics": ["age", "gender"],
        "Other": ["region", "device", "favorite_genre"],
    },
    "Telco": {
        "Tenure": ["tenure"],
        "Price & spend": ["MonthlyCharges", "TotalCharges"],
        "Commitment & billing": ["Contract", "PaymentMethod", "PaperlessBilling"],
        "Plan & services": ["PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
                            "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
                            "StreamingMovies"],
        "Demographics": ["gender", "SeniorCitizen", "Partner", "Dependents"],
    },
    "KKBox (pop. A)": {
        "Engagement": ["log_days_active", "log_active_share", "log_secs_per_day", "log_unq_per_day",
                       "log_completion_share", "log_skip_share", "log_recent7_secs_per_day",
                       "log_trend_ratio"],
        "Recency": ["log_days_since_last"],
        "Tenure": ["mem_tenure_days", "tx_days_since_first"],
        "Price & spend": ["tx_last_list_price", "tx_last_paid", "tx_last_discount", "tx_total_paid",
                          "tx_any_free"],
        "Commitment & billing": ["tx_last_auto_renew", "tx_auto_renew_share", "tx_last_is_cancel",
                                 "tx_cancel_count", "tx_last_payment_method", "tx_n_payment_methods",
                                 "tx_last_plan_days", "tx_mean_plan_days", "tx_count", "tx_count_90d",
                                 "tx_days_to_expiry", "log_window_days"],
        "Demographics": ["mem_age", "mem_gender"],
        "Other": ["mem_city", "mem_registered_via", "mem_has_record"],
    },
}
COLORS = {"Netflix (synthetic)": "#257de0", "Telco": "#f47230", "KKBox (pop. A)": "#00b894"}
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
N_REPEATS, KKBOX_TEST_SAMPLE = 5, 50_000


def load() -> dict:
    import telco  # reuse the canonical Telco cleaning
    nf = pd.read_csv(RAW_DIR / "netflix" / "netflix_customer_churn.csv")
    tc = telco.load()
    kk = pd.read_parquet(PROCESSED_DIR / "kkbox_features.parquet")
    kk = kk[kk.in_pop_a == 1]
    groups = json.loads((RESULTS_DIR / "kkbox_feature_groups.json").read_text())
    kk_cols = groups["mem"] + groups["tx"] + groups["log"]
    data = {
        "Netflix (synthetic)": (nf.drop(columns=["customer_id", "churned"]), nf.churned),
        "Telco": (tc.drop(columns=["customerID", "Churn", "churned"]), tc.churned),
        "KKBox (pop. A)": (kk[kk_cols], kk.is_churn),
    }
    # every column must be mapped to exactly one concept
    for name, (X, _) in data.items():
        mapped = [c for cols in CONCEPTS[name].values() for c in cols]
        assert sorted(mapped) == sorted(X.columns), (name, set(X.columns) ^ set(mapped))
    return data


def grouped_importance(name, X, y) -> list[dict]:
    y = y.astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE, stratify=y,
                                              random_state=RANDOM_STATE)
    large = len(X) > 100_000
    if large:
        _, X_te, _, y_te = train_test_split(X_te, y_te, test_size=KKBOX_TEST_SAMPLE, stratify=y_te,
                                            random_state=RANDOM_STATE)
    models = make_models(y_tr, large=large)
    rng = np.random.default_rng(RANDOM_STATE)
    rows = []
    for mname in ("gradient_boosting", "random_forest"):
        pipe = Pipeline([("prep", make_preprocessor(X)), ("model", models[mname])]).fit(X_tr, y_tr)
        base = roc_auc_score(y_te, pipe.predict_proba(X_te)[:, 1])
        for concept, cols in CONCEPTS[name].items():
            for r in range(N_REPEATS):
                Xp = X_te.copy()
                perm = rng.permutation(len(Xp))
                Xp[cols] = X_te[cols].iloc[perm].to_numpy()   # same shuffle for every column in the group
                drop = base - roc_auc_score(y_te, pipe.predict_proba(Xp)[:, 1])
                rows.append({"dataset": name, "model": mname, "concept": concept, "repeat": r,
                             "n_columns": len(cols), "base_auc": base, "auc_drop": drop})
        print(f"  {name} {mname}: base test ROC-AUC {base:.3f}")
    return rows


def plot(summary: pd.DataFrame) -> None:
    datasets = list(CONCEPTS)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), sharey=True, sharex=True)
    xmax = (summary.auc_drop_mean + summary.auc_drop_sd).max() * 1.25
    ypos = np.arange(len(CONCEPT_ORDER))[::-1]
    for ax, ds in zip(axes, datasets):
        s = summary[summary.dataset == ds].set_index("concept")
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=INK_2, labelsize=9, length=0)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for y0, concept in zip(ypos, CONCEPT_ORDER):
            if concept not in s.index:
                ax.text(xmax * 0.01, y0, "not in data", va="center", fontsize=8, color=INK_2, style="italic")
                continue
            v, sd = s.loc[concept, "auc_drop_mean"], s.loc[concept, "auc_drop_sd"]
            ax.barh(y0, max(v, 0), height=0.62, color=COLORS[ds])
            ax.errorbar(max(v, 0), y0, xerr=sd, color=INK_2, capsize=2, linewidth=0.8)
            ax.text(max(v, 0) + sd + xmax * 0.015, y0, f"{v:.3f}", va="center", fontsize=8, color=INK)
        base = summary[summary.dataset == ds].base_auc.iloc[0]
        ax.set_title(f"{ds}\nfull-model test ROC-AUC {base:.3f}", fontsize=10, color=INK, loc="left")
        ax.set_xlim(0, xmax)
        ax.set_xlabel("ROC-AUC lost when the concept is shuffled", color=INK_2, fontsize=9)
    axes[0].set_yticks(ypos, CONCEPT_ORDER, color=INK)
    fig.suptitle("Which kinds of information each churn model depends on",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.005, "Grouped permutation importance, mean of LightGBM and random forest x 5 shuffles; "
             "error bars = 1 SD.", fontsize=8, color=INK_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG_DIR / "driver_concepts.png", dpi=170, facecolor="white")
    plt.close(fig)


def main():
    rows = []
    for name, (X, y) in load().items():
        rows += grouped_importance(name, X, y)
    raw = pd.DataFrame(rows)
    summary = (raw.groupby(["dataset", "concept"])
               .agg(n_columns=("n_columns", "first"), base_auc=("base_auc", "mean"),
                    auc_drop_mean=("auc_drop", "mean"), auc_drop_sd=("auc_drop", "std"))
               .reset_index())
    summary["rank_in_dataset"] = summary.groupby("dataset").auc_drop_mean.rank(ascending=False).astype(int)
    summary = summary.sort_values(["dataset", "rank_in_dataset"])
    summary.round(4).to_csv(RESULTS_DIR / "driver_concepts.csv", index=False)
    raw.to_csv(RESULTS_DIR / "driver_concepts_raw.csv", index=False)
    plot(summary)
    print("\n" + summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
