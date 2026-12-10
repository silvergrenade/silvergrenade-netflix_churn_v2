"""KKBox exploratory plots (population A), matching the Netflix/Telco EDA figures.

Outputs:
  results/figures/kkbox_churn_rate_by_billing.png   churn rate by auto-renew, cancel, plan length, payment method
  results/figures/kkbox_listening_by_autorenew.png  churn rate by listening quintile, split by auto-renew
                                                    (the masking effect in DECISIONS.md D10)
  results/kkbox_eda_tables.csv
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import FIG_DIR, PROCESSED_DIR, RESULTS_DIR

BAR, AUTO, MANUAL = "#257de0", "#257de0", "#f47230"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=8.5, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def rate_table(a, col, labels=None, top=None):
    t = a.groupby(col, observed=True).is_churn.agg(users="size", churn_rate="mean")
    t = t[t.users >= 100]                       # a rate from a handful of users is not evidence
    if top:
        t = t.sort_values("users", ascending=False).head(top)
    if labels:
        t.index = [labels.get(i, i) for i in t.index]
    return t.sort_values("churn_rate")


def main():
    f = pd.read_parquet(PROCESSED_DIR / "kkbox_features.parquet")
    a = f[f.in_pop_a == 1].copy()
    overall = a.is_churn.mean()

    a["plan_len"] = pd.cut(a.tx_last_plan_days, [-1, 0, 7, 30, 89, 10_000],
                           labels=["0 days (free)", "1-7 days", "8-30 days", "31-89 days", "90+ days"])
    panels = [
        ("Last transaction: auto-renew", rate_table(a, "tx_last_auto_renew", {0: "Off", 1: "On"})),
        ("Last transaction: cancelled", rate_table(a, "tx_last_is_cancel", {0: "No", 1: "Yes"})),
        ("Last plan length", rate_table(a, "plan_len")),
        ("Payment method (8 most common)", rate_table(a, "tx_last_payment_method", top=8)),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
    rows = []
    for ax, (title, t) in zip(axes, panels):
        style(ax)
        y = np.arange(len(t))
        ax.barh(y, t.churn_rate, height=0.62, color=BAR)
        for yi, (lab, r) in zip(y, t.iterrows()):
            ax.text(r.churn_rate + 0.01, yi, f"{r.churn_rate:.1%}  (n={int(r.users):,})",
                    va="center", fontsize=7.5, color=INK)
            rows.append({"panel": title, "group": str(lab), "users": int(r.users), "churn_rate": r.churn_rate})
        ax.set_yticks(y, [str(i) for i in t.index], color=INK)
        ax.axvline(overall, color=INK_2, ls="--", lw=0.8)
        ax.set_xlim(0, min(1.0, t.churn_rate.max() * 1.6 + 0.05))
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("churn rate", color=INK_2, fontsize=8.5)
    fig.suptitle("KKBox (users expiring in March 2017): churn rate by billing behaviour before March 1",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.005, f"Dashed line = overall churn rate ({overall:.1%}). Groups with fewer than 100 users omitted.",
             fontsize=8, color=INK_2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG_DIR / "kkbox_churn_rate_by_billing.png", dpi=170, facecolor="white")
    plt.close(fig)

    # ---- masking effect: listening quintile x auto-renew
    feats = [("log_active_share", "Share of days active before expiry"),
             ("log_days_since_last", "Days since last listen (at cutoff)")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    for ax, (col, label) in zip(axes, feats):
        ax.set_facecolor("white")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=INK_2, labelsize=8.5)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        q = pd.qcut(a[col].rank(method="first"), 5, labels=[f"Q{i}" for i in range(1, 6)])
        for ar, color, name in [(1, AUTO, "Auto-renew on"), (0, MANUAL, "Auto-renew off")]:
            m = a.tx_last_auto_renew == ar
            g = a[m].groupby(q[m], observed=True).is_churn
            r, n = g.mean(), g.size()
            ax.plot(range(5), r.values, marker="o", ms=8, lw=2, color=color, markeredgecolor="white",
                    markeredgewidth=2, label=name)
            ax.annotate(name, (4, r.values[-1]), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=8.5, color=INK)
            for qi, v in enumerate(r.values):
                rows.append({"panel": f"{label} x auto-renew", "group": f"{name} Q{qi+1}",
                             "users": int(n.iloc[qi]), "churn_rate": v})
        pooled = a.groupby(q, observed=True).is_churn.mean()
        ax.plot(range(5), pooled.values, lw=1.5, ls="--", color=INK_2, label="All users (pooled)")
        ax.annotate("All users", (4, pooled.values[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=INK_2)
        ax.set_xticks(range(5), ["Q1\nlowest", "Q2", "Q3", "Q4", "Q5\nhighest"])
        ax.set_xlim(-0.3, 5.2)
        ax.set_yscale("log")
        ax.set_yticks([0.02, 0.05, 0.1, 0.2, 0.5], ["2%", "5%", "10%", "20%", "50%"])
        ax.minorticks_off()
        ax.set_title(label, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("quintile of users", color=INK_2, fontsize=8.5)
        ax.set_ylabel("churn rate (log scale)", color=INK_2, fontsize=8.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8.5, loc="lower center", ncol=3)
    fig.suptitle("Listening predicts churn within each billing group; pooling the groups flattens it",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIG_DIR / "kkbox_listening_by_autorenew.png", dpi=170, facecolor="white")
    plt.close(fig)

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "kkbox_eda_tables.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
