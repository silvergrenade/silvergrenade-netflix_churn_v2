"""Decision layer (proposal step 6): turn KKBox churn probabilities into a cost-based retention list.

Held-out test set of population A (same 80/20 split as evaluate.run_experiment), LightGBM refit
on the training 80%. Strategies compared when contacting the top-k users:
  * model     rank by predicted churn probability
  * rule      contact users whose last transaction had auto-renew off (no model needed)
  * random    expected value of contacting k random users

Net value (ASSUMPTIONS, not data - the dataset contains no costs or offer outcomes):
  value of a saved customer V = 6 x median monthly list price (from the data)
  cost per contact          c = 1/3 x median monthly list price (a discount offer)
  save rate                 s = 25% of contacted churners renew because of the offer
  net(k) = s * churners_in_top_k * V - k * c
Sensitivity: s in {10%, 25%, 50%}, c in {1/6, 1/3, 2/3} of a month.

Outputs: results/retention_gains.csv, results/retention_value.csv, results/retention_sensitivity.csv,
         results/retention_list_top1000.csv, results/figures/retention_gains_value.png
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from config import FIG_DIR, PROCESSED_DIR, RANDOM_STATE, RESULTS_DIR, TEST_SIZE
from evaluate import make_models, make_preprocessor

MODEL_C, RULE_C, RANDOM_C = "#257de0", "#f47230", "#666666"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
MONTHS_SAVED, SAVE_RATE, COST_SHARE = 6, 0.25, 1 / 3


def net_value(captured, k, V, c, s):
    return s * captured * V - k * c


def main():
    f = pd.read_parquet(PROCESSED_DIR / "kkbox_features.parquet")
    a = f[f.in_pop_a == 1].set_index("msno")
    groups = json.loads((RESULTS_DIR / "kkbox_feature_groups.json").read_text())
    cols = groups["mem"] + groups["tx"] + groups["log"]
    X, y = a[cols], a.is_churn.astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE, stratify=y,
                                              random_state=RANDOM_STATE)
    pipe = Pipeline([("prep", make_preprocessor(X)),
                     ("model", make_models(y_tr, large=True)["gradient_boosting"])]).fit(X_tr, y_tr)
    p = pipe.predict_proba(X_te)[:, 1]

    monthly = float(a.loc[a.tx_last_plan_days.between(28, 31), "tx_last_list_price"].median())
    V, c = MONTHS_SAVED * monthly, COST_SHARE * monthly
    n, total_churn = len(y_te), int(y_te.sum())
    print(f"test users {n:,}, churners {total_churn:,} ({y_te.mean():.1%}); median monthly price {monthly:.0f} "
          f"-> V={V:.0f}, c={c:.0f}, save rate {SAVE_RATE:.0%}")

    # cumulative churners captured when contacting top-k
    y_model = y_te.to_numpy()[np.argsort(-p)]
    cap_model = np.concatenate([[0], np.cumsum(y_model)])
    rule_mask = (X_te.tx_last_auto_renew == 0).to_numpy()
    # rule: auto-renew-off users first (ordered randomly among themselves), then the rest
    rng = np.random.default_rng(RANDOM_STATE)
    order_rule = np.concatenate([rng.permutation(np.where(rule_mask)[0]), rng.permutation(np.where(~rule_mask)[0])])
    cap_rule = np.concatenate([[0], np.cumsum(y_te.to_numpy()[order_rule])])
    k = np.arange(n + 1)
    cap_random = k * total_churn / n
    n_rule = int(rule_mask.sum())

    gains = pd.DataFrame({"share_contacted": k / n, "model": cap_model / total_churn,
                          "rule": cap_rule / total_churn, "random": cap_random / total_churn})
    gains.iloc[:: max(1, n // 400)].to_csv(RESULTS_DIR / "retention_gains.csv", index=False)

    val = pd.DataFrame({"k": k, "model": net_value(cap_model, k, V, c, SAVE_RATE),
                        "rule": net_value(cap_rule, k, V, c, SAVE_RATE),
                        "random": net_value(cap_random, k, V, c, SAVE_RATE)})
    best_k = int(val.model.idxmax())
    summary = {
        "test_users": n, "churners": total_churn, "monthly_price": monthly, "V": V, "c": c, "save_rate": SAVE_RATE,
        "model_best_k": best_k, "model_best_share": best_k / n, "model_best_net": float(val.model[best_k]),
        "model_best_precision": float(cap_model[best_k] / best_k), "model_best_recall": float(cap_model[best_k] / total_churn),
        "rule_k": n_rule, "rule_net": float(val.rule[n_rule]), "rule_recall": float(cap_rule[n_rule] / total_churn),
        "rule_precision": float(cap_rule[n_rule] / n_rule),
        "model_at_rule_k_net": float(val.model[n_rule]), "model_at_rule_k_recall": float(cap_model[n_rule] / total_churn),
        "contact_all_net": float(val.model[n]),
    }
    pd.Series(summary).to_csv(RESULTS_DIR / "retention_value.csv", header=["value"])
    for key, v in summary.items():
        print(f"  {key}: {v:,.3f}" if isinstance(v, float) else f"  {key}: {v:,}")

    sens = []
    for s in (0.10, 0.25, 0.50):
        for share in (1 / 6, 1 / 3, 2 / 3):
            cc = share * monthly
            vm = net_value(cap_model, k, V, cc, s)
            bk = int(vm.argmax())
            sens.append({"save_rate": s, "cost_months": round(share, 3), "best_k_share": round(bk / n, 4),
                         "model_net": round(vm[bk]), "rule_net": round(net_value(cap_rule[n_rule], n_rule, V, cc, s)),
                         "contact_all_net": round(vm[n]),
                         "breakeven_precision": round(cc / (s * V), 4)})
    sens = pd.DataFrame(sens)
    sens.to_csv(RESULTS_DIR / "retention_sensitivity.csv", index=False)
    print("\n" + sens.to_string(index=False))

    top = pd.DataFrame({"churn_probability": p, "actual_churn": y_te.to_numpy(),
                        "auto_renew_last": X_te.tx_last_auto_renew.to_numpy(),
                        "cancelled_last": X_te.tx_last_is_cancel.to_numpy(),
                        "days_since_last_listen": X_te.log_days_since_last.to_numpy()},
                       index=X_te.index).sort_values("churn_probability", ascending=False).head(1000)
    top.insert(0, "rank", range(1, len(top) + 1))
    top.round(4).to_csv(RESULTS_DIR / "retention_list_top1000.csv")

    # ---- figure: gains + net value
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax in (ax1, ax2):
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        for s_ in ("left", "bottom"):
            ax.spines[s_].set_color(GRID)
        ax.tick_params(colors=INK_2, labelsize=8.5)
        ax.grid(color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    x = k / n * 100
    for col, color, label in [("model", MODEL_C, "Model ranking"), ("rule", RULE_C, "Rule: auto-renew off first"),
                              ("random", RANDOM_C, "Random")]:
        ax1.plot(x, gains[col] * 100, color=color, lw=2, ls="--" if col == "random" else "-", label=label)
    ax1.plot([n_rule / n * 100], [cap_rule[n_rule] / total_churn * 100], "o", ms=8, color=RULE_C,
             markeredgecolor="white", markeredgewidth=2)
    ax1.annotate(f"rule contacts {n_rule / n:.0%}, catches {cap_rule[n_rule] / total_churn:.0%}",
                 (n_rule / n * 100, cap_rule[n_rule] / total_churn * 100), xytext=(10, -14),
                 textcoords="offset points", fontsize=8, color=INK)
    ax1.plot([n_rule / n * 100], [cap_model[n_rule] / total_churn * 100], "o", ms=8, color=MODEL_C,
             markeredgecolor="white", markeredgewidth=2)
    ax1.annotate(f"model, same budget: {cap_model[n_rule] / total_churn:.0%}",
                 (n_rule / n * 100, cap_model[n_rule] / total_churn * 100), xytext=(10, 4),
                 textcoords="offset points", fontsize=8, color=INK)
    ax1.set_xlim(0, 100); ax1.set_ylim(0, 102)
    ax1.set_xlabel("% of users contacted (highest risk first)", color=INK_2, fontsize=9)
    ax1.set_ylabel("% of all churners reached", color=INK_2, fontsize=9)
    ax1.set_title("Gains: who to contact", fontsize=10.5, color=INK, loc="left")
    ax1.legend(frameon=False, fontsize=8.5, loc="lower right")

    scale = 1e6
    for col, color, label in [("model", MODEL_C, "Model ranking"), ("rule", RULE_C, "Rule: auto-renew off first"),
                              ("random", RANDOM_C, "Random")]:
        ax2.plot(x, val[col] / scale, color=color, lw=2, ls="--" if col == "random" else "-", label=label)
    ax2.axhline(0, color=INK_2, lw=0.8)
    ax2.plot([best_k / n * 100], [val.model[best_k] / scale], "o", ms=8, color=MODEL_C,
             markeredgecolor="white", markeredgewidth=2)
    ax2.annotate(f"best: contact top {best_k / n:.1%}\nnet {val.model[best_k] / scale:.2f}M",
                 (best_k / n * 100, val.model[best_k] / scale), xytext=(150, -12), textcoords="offset points",
                 fontsize=8, color=INK, arrowprops=dict(arrowstyle="-", color=INK_2, lw=0.7))
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("% of users contacted (highest risk first)", color=INK_2, fontsize=9)
    ax2.set_ylabel("net value (millions, KKBox price units)", color=INK_2, fontsize=9)
    ax2.set_title("Net value of a retention campaign (assumed costs)", fontsize=10.5, color=INK, loc="left")
    fig.suptitle(f"KKBox retention targeting on {n:,} held-out users ({y_te.mean():.1%} churn)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.005, f"Assumptions (not in the data): a saved customer is worth {MONTHS_SAVED} months "
             f"({V:.0f}); an offer costs {COST_SHARE:.2g} month ({c:.0f}); {SAVE_RATE:.0%} of contacted churners "
             f"are saved. Median monthly price {monthly:.0f} from the data.", fontsize=8, color=INK_2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG_DIR / "retention_gains_value.png", dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
