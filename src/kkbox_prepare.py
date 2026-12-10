"""Step 1 of KKBox: combine both transaction files into one pre-March table for labeled users.

transactions.csv (21.5M rows, Jan 2015 - Feb 28 2017) is read in 2M-row chunks and filtered to
labeled users, so memory stays flat. transactions_v2.csv overlaps it; exact duplicates are
dropped. Only rows dated before 2017-03-01 are kept: March rows are mostly the renewals that
define the label (DECISIONS.md D7, D8).

Output: data/processed/kkbox_transactions_pre_march.parquet  (read by kkbox_features.py)
Usage:  python kkbox_prepare.py [--out PATH]
"""
import argparse
import time

import pandas as pd

from config import PROCESSED_DIR, RAW_DIR

KK = RAW_DIR / "kkbox"
DTYPES = {"payment_method_id": "int16", "payment_plan_days": "int16", "plan_list_price": "int32",
          "actual_amount_paid": "int32", "is_auto_renew": "int8", "transaction_date": "int32",
          "membership_expire_date": "int32", "is_cancel": "int8"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(PROCESSED_DIR / "kkbox_transactions_pre_march.parquet"))
    args = ap.parse_args()
    t0 = time.time()
    keep = set(pd.read_csv(KK / "train_v2.csv").msno)

    parts, total = [], 0
    for chunk in pd.read_csv(KK / "transactions.csv", dtype=DTYPES, chunksize=2_000_000):
        total += len(chunk)
        parts.append(chunk[chunk.msno.isin(keep)])
    old = pd.concat(parts, ignore_index=True)
    v2 = pd.read_csv(KK / "transactions_v2.csv", dtype=DTYPES)
    v2 = v2[v2.msno.isin(keep)]

    both = pd.concat([old, v2], ignore_index=True)
    n = len(both)
    both = both.drop_duplicates()
    pre = both[both.transaction_date < 20170301]
    pre.to_parquet(args.out, index=False)
    print(f"transactions.csv rows: {total:,}; labeled-user rows: {len(old):,} + v2 {len(v2):,}; "
          f"duplicates dropped: {n - len(both):,}; pre-March rows saved: {len(pre):,} "
          f"-> {args.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
