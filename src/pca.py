"""PCA on each dataset: how separable are churners in the directions of greatest variance?

PCA is unsupervised (never sees the label). For each dataset we:
  1. apply the same preprocessing the models use (evaluate.make_preprocessor)
  2. fit PCA (computed via SVD) and record explained variance
  3. score separability: 5-fold CV ROC-AUC of logistic regression on PC1+PC2 only (and on PC1-10)
  4. record the top loadings (which original features build each component)

Outputs: results/pca_summary.csv, results/pca_loadings.csv,
         results/figures/pca_scatter.png, results/figures/pca_explained_variance.png
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import FIG_DIR, PROCESSED_DIR, RANDOM_STATE, RAW_DIR, RESULTS_DIR


def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Same encoding as evaluate.make_preprocessor, but scale BEFORE imputing so the
    "was missing" flags stay 0/1. Standardizing a rare flag (e.g. 0.1% ones) turns its ones
    into ~30, and PCA, which chases variance, would build a component out of it."""
    num = X.select_dtypes(include="number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    return ColumnTransformer([
        ("num", Pipeline([("scale", StandardScaler()),
                          ("impute", SimpleImputer(strategy="median", add_indicator=True))]), num),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20))]), cat),
    ])

# validated with the dataviz palette checker (all checks pass; orange/aqua get direct labels)
STAYED, CHURNED = "#257de0", "#f47230"
DATASET_COLORS = {"Netflix (synthetic)": "#257de0", "Telco": "#f47230", "KKBox (pop. A)": "#00b894"}
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
N_FIT_KKBOX, N_PLOT = 100_000, 6_000


def load_datasets() -> dict:
    nf = pd.read_csv(RAW_DIR / "netflix" / "netflix_customer_churn.csv")
    tc = pd.read_csv(next((RAW_DIR / "telco").glob("*.csv")))
    tc["TotalCharges"] = pd.to_numeric(tc.TotalCharges.astype(str).str.strip(), errors="coerce").fillna(0)
    tc["SeniorCitizen"] = tc.SeniorCitizen.map({0: "No", 1: "Yes"})
    for c in tc.select_dtypes(exclude="number").columns:
        tc[c] = tc[c].replace({"No internet service": "No", "No phone service": "No"})
    kk = pd.read_parquet(PROCESSED_DIR / "kkbox_features.parquet")
    kk = kk[kk.in_pop_a == 1]
    groups = json.loads((RESULTS_DIR / "kkbox_feature_groups.json").read_text())
    kk_cols = groups["mem"] + groups["tx"] + groups["log"]
    _, kk = train_test_split(kk, test_size=N_FIT_KKBOX, stratify=kk.is_churn, random_state=RANDOM_STATE)
    return {
        "Netflix (synthetic)": (nf.drop(columns=["customer_id", "churned"]), nf.churned),
        "Telco": (tc.drop(columns=["customerID", "Churn"]), (tc.Churn == "Yes").astype(int)),
        "KKBox (pop. A)": (kk[kk_cols], kk.is_churn),
    }


def analyse(name, X, y):
    prep = make_preprocessor(X)
    Z = prep.fit_transform(X)
    Z = Z.toarray() if sparse.issparse(Z) else np.asarray(Z)
    feat_names = prep.get_feature_names_out()
    pca = PCA(n_components=min(10, Z.shape[1]), random_state=RANDOM_STATE).fit(Z)
    P = pca.transform(Z)
    evr = pca.explained_variance_ratio_

    # full spectrum to find how many components reach 80% of the variance
    full = PCA(random_state=RANDOM_STATE).fit(Z)
    cum = np.cumsum(full.explained_variance_ratio_)

    skf = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    lr = LogisticRegression(max_iter=2000, class_weight="balanced")
    auc2 = cross_val_score(lr, P[:, :2], y, cv=skf, scoring="roc_auc").mean()
    auc10 = cross_val_score(lr, P, y, cv=skf, scoring="roc_auc").mean()

    loadings = []
    for k in range(2):
        comp = pd.Series(pca.components_[k], index=feat_names)
        for f in comp.abs().sort_values(ascending=False).index[:6]:
            loadings.append({"dataset": name, "component": f"PC{k+1}",
                             "feature": f.split("__", 1)[-1], "loading": round(comp[f], 3)})
    summary = {"dataset": name, "n_rows_fit": len(X), "n_encoded_columns": Z.shape[1],
               "pc1_var": round(evr[0], 3), "pc2_var": round(evr[1], 3),
               "pc1_2_cum_var": round(evr[:2].sum(), 3),
               "n_components_for_80pct": int(np.searchsorted(cum, 0.80) + 1),
               "cv_auc_logreg_pc1_2": round(auc2, 3), "cv_auc_logreg_pc1_10": round(auc10, 3)}
    return summary, loadings, P[:, :2], cum


def style(ax):
    ax.set_facecolor("white")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def main():
    datasets = load_datasets()
    summaries, loadings, points, curves = [], [], {}, {}
    for name, (X, y) in datasets.items():
        s, l, P2, cum = analyse(name, X, y.astype(int).reset_index(drop=True))
        summaries.append(s); loadings += l; points[name] = (P2, y.to_numpy()); curves[name] = cum
        print(f"{name}: PC1+PC2 explain {s['pc1_2_cum_var']:.1%}; "
              f"LR on PC1+PC2 AUC {s['cv_auc_logreg_pc1_2']:.3f}, on PC1-10 {s['cv_auc_logreg_pc1_10']:.3f}")

    pd.DataFrame(summaries).to_csv(RESULTS_DIR / "pca_summary.csv", index=False)
    pd.DataFrame(loadings).to_csv(RESULTS_DIR / "pca_loadings.csv", index=False)

    # --- scatter: one panel per dataset, stayed underneath, churned on top
    rng = np.random.default_rng(RANDOM_STATE)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    summ = {s["dataset"]: s for s in summaries}
    for ax, (name, (P2, y)) in zip(axes, points.items()):
        idx = rng.choice(len(y), size=min(N_PLOT, len(y)), replace=False)
        P2, y = P2[idx], y[idx]
        style(ax)
        ax.scatter(P2[y == 0, 0], P2[y == 0, 1], s=7, c=STAYED, alpha=0.35, linewidths=0, label="Stayed")
        ax.scatter(P2[y == 1, 0], P2[y == 1, 1], s=7, c=CHURNED, alpha=0.6, linewidths=0, label="Churned")
        lo, hi = np.percentile(P2, [0.5, 99.5], axis=0)
        pad = (hi - lo) * 0.08
        ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0]); ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
        s = summ[name]
        ax.set_title(f"{name}\nPC1+PC2: {s['pc1_2_cum_var']:.0%} of variance · "
                     f"churn AUC from 2 PCs: {s['cv_auc_logreg_pc1_2']:.2f}",
                     fontsize=10, color=INK, loc="left")
        ax.set_xlabel(f"PC1 ({s['pc1_var']:.0%})", color=INK_2, fontsize=9)
        ax.set_ylabel(f"PC2 ({s['pc2_var']:.0%})", color=INK_2, fontsize=9)
    leg = axes[0].legend(loc="upper right", frameon=False, fontsize=9, markerscale=2.5)
    for t in leg.get_texts():
        t.set_color(INK)
    fig.suptitle("Customers projected onto their first two principal components",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "pca_scatter.png", dpi=170, facecolor="white")
    plt.close(fig)

    # --- cumulative explained variance, one line per dataset, direct labels at line ends
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    style(ax)
    offsets = {"Netflix (synthetic)": (6, -14), "Telco": (-8, 12), "KKBox (pop. A)": (8, -26)}
    for name, cum in curves.items():
        k = np.arange(1, min(len(cum), 30) + 1)
        ax.plot(k, cum[: len(k)], color=DATASET_COLORS[name], linewidth=2, label=name)
        n80 = int(np.searchsorted(cum, 0.80) + 1)                 # first k reaching 80%
        ax.plot([n80], [cum[n80 - 1]], "o", ms=8, color=DATASET_COLORS[name],
                markeredgecolor="white", markeredgewidth=2, zorder=3)
        ax.annotate(f"{name}: {n80} PCs", (n80, cum[n80 - 1]), xytext=offsets[name],
                    textcoords="offset points", fontsize=8.5, color=INK, ha="left" if offsets[name][0] > 0 else "right")
    ax.axhline(0.8, color=INK_2, linewidth=0.8, linestyle="--")
    ax.annotate("80% of variance", (1, 0.8), xytext=(2, 4), textcoords="offset points",
                fontsize=8, color=INK_2)
    ax.set_xlabel("Number of principal components", color=INK_2, fontsize=9)
    ax.set_ylabel("Cumulative share of variance", color=INK_2, fontsize=9)
    ax.set_ylim(0, 1.02)
    ax.set_xlim(1, 30)
    ax.set_title("How many components it takes to describe each dataset",
                 fontsize=11, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "pca_explained_variance.png", dpi=170, facecolor="white")
    plt.close(fig)

    print("\n" + pd.DataFrame(summaries).to_string(index=False))
    print("\n" + pd.DataFrame(loadings).to_string(index=False))


if __name__ == "__main__":
    main()
