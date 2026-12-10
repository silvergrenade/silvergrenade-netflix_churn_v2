"""Build one leak-free feature row per labeled KKBox user.

Prediction point: each user's *cutoff* date. No feature uses data on or after it.
  * Expiry known on Feb 28 = latest membership_expire_date among pre-March transactions.
  * cutoff = expiry clamped to [Mar 1, Apr 1]  (see DECISIONS.md D9)
Populations:
  * A (main):        expiry in March 2017  -> in_pop_a = 1
  * B (sensitivity): every labeled user

Inputs:  data/raw/kkbox/{train_v2,members_v3,user_logs_v2}.csv
         data/processed/kkbox_transactions_pre_march.parquet  (built during profiling, D8)
Outputs: data/processed/kkbox_features.parquet, table kkbox_features in data/churn.db,
         results/kkbox_feature_groups.json
"""
import json
import sqlite3
import time

import numpy as np
import pandas as pd

from config import DB_PATH, PROCESSED_DIR, RAW_DIR, RESULTS_DIR

KK = RAW_DIR / "kkbox"
MAR1 = pd.Timestamp("2017-03-01")


def ymd(s: pd.Series) -> pd.Series:
    """KKBox stores dates as integers like 20170315."""
    return pd.to_datetime(s.astype("Int64").astype(str), format="%Y%m%d", errors="coerce")


# ---------------------------------------------------------------- population + cutoff
def population() -> tuple[pd.DataFrame, pd.DataFrame]:
    labels = pd.read_csv(KK / "train_v2.csv")
    pre = pd.read_parquet(PROCESSED_DIR / "kkbox_transactions_pre_march.parquet")
    pre = pre[pre.msno.isin(labels.msno)]

    exp = ymd(pre.groupby("msno").membership_expire_date.max()).rename("expiry")
    pop = labels.set_index("msno").join(exp)
    pop["in_pop_a"] = ((pop.expiry >= MAR1) & (pop.expiry < "2017-04-01")).astype(int)
    pop["cutoff"] = pop.expiry.fillna(MAR1).clip(MAR1, pd.Timestamp("2017-04-01"))
    pop["cutoff_day"] = (pop.cutoff - MAR1).dt.days + 1  # March day number; logs with day < this are allowed
    return pop, pre


# ---------------------------------------------------------------- members
def member_features(pop: pd.DataFrame) -> pd.DataFrame:
    m = pd.read_csv(KK / "members_v3.csv")
    m = m[m.msno.isin(pop.index)].drop_duplicates("msno").set_index("msno")
    f = pd.DataFrame(index=pop.index)
    f["mem_has_record"] = pop.index.isin(m.index).astype(int)
    m = m.reindex(pop.index)
    f["mem_age"] = m.bd.where(m.bd.between(10, 80))             # 0 / 1000 / negative -> missing
    f["mem_gender"] = m.gender.fillna("missing").astype(str)
    as_label = lambda s: s.astype("Int64").astype(str).replace("<NA>", "missing").fillna("missing")
    f["mem_city"] = as_label(m.city)
    f["mem_registered_via"] = as_label(m.registered_via)
    f["mem_tenure_days"] = (MAR1 - ymd(m.registration_init_time)).dt.days
    return f


# ---------------------------------------------------------------- transactions (all < Mar 1)
def transaction_features(pop: pd.DataFrame, pre: pd.DataFrame) -> pd.DataFrame:
    pre = pre.sort_values(["msno", "transaction_date", "membership_expire_date"])
    g = pre.groupby("msno")
    last = g.tail(1).set_index("msno")
    f = pd.DataFrame({
        "tx_count": g.size(),
        "tx_count_90d": pre[pre.transaction_date >= 20161201].groupby("msno").size(),
        "tx_cancel_count": g.is_cancel.sum(),
        "tx_auto_renew_share": g.is_auto_renew.mean(),
        "tx_mean_plan_days": g.payment_plan_days.mean(),
        "tx_total_paid": g.actual_amount_paid.sum(),
        "tx_n_payment_methods": g.payment_method_id.nunique(),
        "tx_any_free": (pre.actual_amount_paid == 0).groupby(pre.msno).any().astype(int),
        "tx_days_since_first": (MAR1 - ymd(g.transaction_date.min())).dt.days,
        "tx_last_auto_renew": last.is_auto_renew,
        "tx_last_is_cancel": last.is_cancel,
        "tx_last_plan_days": last.payment_plan_days,
        "tx_last_list_price": last.plan_list_price,
        "tx_last_paid": last.actual_amount_paid,
        "tx_last_discount": last.plan_list_price - last.actual_amount_paid,
        "tx_last_payment_method": last.payment_method_id.astype(str),
    }).reindex(pop.index)
    f["tx_count_90d"] = f.tx_count_90d.fillna(0).where(f.tx_count.notna())
    f["tx_days_to_expiry"] = (pop.expiry - MAR1).dt.days
    f["tx_last_payment_method"] = f.tx_last_payment_method.fillna("missing")
    return f


# ---------------------------------------------------------------- listening logs (March, < cutoff)
def log_features(pop: pd.DataFrame, chunksize: int = 3_000_000) -> pd.DataFrame:
    cutoff_day = pop.cutoff_day
    nums = ["num_25", "num_50", "num_75", "num_985", "num_100"]
    dtypes = {"date": "int32", "num_unq": "int32", "total_secs": "float64", **{c: "int32" for c in nums}}
    partials, n_rows, n_kept, n_clipped = [], 0, 0, 0
    for chunk in pd.read_csv(KK / "user_logs_v2.csv", dtype=dtypes, chunksize=chunksize):
        n_rows += len(chunk)
        chunk = chunk[chunk.msno.isin(cutoff_day.index)]
        chunk["day"] = chunk.date - 20170300
        chunk["cut"] = chunk.msno.map(cutoff_day)
        chunk = chunk[chunk.day < chunk.cut]                       # the leakage rule
        bad = (chunk.total_secs < 0) | (chunk.total_secs > 86400)
        n_clipped += int(bad.sum())
        chunk["total_secs"] = chunk.total_secs.clip(0, 86400)
        chunk["recent"] = chunk.day >= chunk.cut - 7               # last 7 days before cutoff
        chunk["recent_secs"] = chunk.total_secs.where(chunk.recent, 0)
        chunk["n_plays"] = chunk[nums].sum(axis=1)
        n_kept += len(chunk)
        partials.append(chunk.groupby("msno").agg(
            days_active=("day", "size"), last_day=("day", "max"), secs=("total_secs", "sum"),
            recent_secs=("recent_secs", "sum"), unq=("num_unq", "sum"), plays=("n_plays", "sum"),
            n25=("num_25", "sum"), n100=("num_100", "sum")))
    agg = pd.concat(partials).groupby(level=0).agg(
        {"days_active": "sum", "last_day": "max", "secs": "sum", "recent_secs": "sum",
         "unq": "sum", "plays": "sum", "n25": "sum", "n100": "sum"}).reindex(pop.index)
    print(f"  logs: {n_rows:,} rows read, {n_kept:,} kept (labeled user, before cutoff), "
          f"{n_clipped:,} total_secs values clipped")

    window = (cutoff_day - 1).astype(float)                       # days Mar 1 .. cutoff-1
    has_window = window > 0
    active = agg.days_active.fillna(0)
    f = pd.DataFrame(index=pop.index)
    f["log_window_days"] = window
    f["log_days_active"] = active.where(has_window)
    f["log_active_share"] = (active / window).where(has_window)
    f["log_secs_per_day"] = (agg.secs.fillna(0) / window).where(has_window)
    f["log_unq_per_day"] = (agg.unq.fillna(0) / window).where(has_window)
    f["log_completion_share"] = agg.n100 / agg.plays.replace(0, np.nan)
    f["log_skip_share"] = agg.n25 / agg.plays.replace(0, np.nan)
    # never active in the window -> treat as silent for the whole window
    f["log_days_since_last"] = (cutoff_day - agg.last_day).fillna(cutoff_day).where(has_window)
    recent_days = np.minimum(window, 7)
    recent_per_day = agg.recent_secs.fillna(0) / recent_days.replace(0, np.nan)
    f["log_recent7_secs_per_day"] = recent_per_day.where(has_window)
    f["log_trend_ratio"] = (recent_per_day / (f.log_secs_per_day + 1)).where(has_window)
    return f


def main():
    t0 = time.time()
    pop, pre = population()
    print(f"labeled users: {len(pop):,}; population A (March expiry): {pop.in_pop_a.sum():,}; "
          f"churn A {pop.loc[pop.in_pop_a == 1, 'is_churn'].mean():.1%}, B {pop.is_churn.mean():.1%}")
    mem = member_features(pop);        print(f"  members done ({time.time()-t0:.0f}s)")
    tx = transaction_features(pop, pre); print(f"  transactions done ({time.time()-t0:.0f}s)")
    del pre
    logs = log_features(pop);          print(f"  logs done ({time.time()-t0:.0f}s)")

    feats = pd.concat([pop[["is_churn", "in_pop_a"]], mem, tx, logs], axis=1)
    feats.index.name = "msno"
    feats.reset_index().to_parquet(PROCESSED_DIR / "kkbox_features.parquet", index=False)
    with sqlite3.connect(DB_PATH) as con:
        feats.reset_index().to_sql("kkbox_features", con, if_exists="replace", index=False,
                                   chunksize=50_000)
    groups = {p: [c for c in feats.columns if c.startswith(p + "_")] for p in ("mem", "tx", "log")}
    (RESULTS_DIR / "kkbox_feature_groups.json").write_text(json.dumps(groups, indent=2))
    print(f"saved {feats.shape[0]:,} rows x {feats.shape[1]} columns ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
