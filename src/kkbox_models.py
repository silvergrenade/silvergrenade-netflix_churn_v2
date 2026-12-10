"""KKBox modeling: ablation on population A + sensitivity run on population B.

Experiments (results/<name>_cv.csv, _test.csv, _importance.csv):
  kkbox_A_mem      members only                     (the "customer-attribute table")
  kkbox_A_mem_tx   members + transactions
  kkbox_A_all      members + transactions + logs    (+ permutation importance)
  kkbox_B_all      all features, all labeled users  (sensitivity check, + importance)

All four A/B runs use the shared protocol in evaluate.py in large-data mode (D11).
Usage:  python kkbox_models.py            full run (~40 min)
        python kkbox_models.py --sample 40000   quick smoke test, names prefixed kkbox_sample_
"""
import argparse
import json
import time

import pandas as pd

from config import PROCESSED_DIR, RANDOM_STATE, RESULTS_DIR
from evaluate import run_experiment, summarize_cv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=0, help="rows per population for a smoke test")
    args = ap.parse_args()

    f = pd.read_parquet(PROCESSED_DIR / "kkbox_features.parquet").set_index("msno")
    groups = json.loads((RESULTS_DIR / "kkbox_feature_groups.json").read_text())
    mem, tx, log = groups["mem"], groups["tx"], groups["log"]

    pops = {"A": f[f.in_pop_a == 1], "B": f}
    prefix = "kkbox"
    if args.sample:
        pops = {k: v.sample(args.sample, random_state=RANDOM_STATE) for k, v in pops.items()}
        prefix = "kkbox_sample"

    experiments = [
        ("A", "mem", mem, ()),
        ("A", "mem_tx", mem + tx, ()),
        ("A", "all", mem + tx + log, ("random_forest", "gradient_boosting")),
        ("B", "all", mem + tx + log, ("random_forest", "gradient_boosting")),
    ]
    all_cv = []
    for pop, label, cols, imp in experiments:
        t0 = time.time()
        d = pops[pop]
        name = f"{prefix}_{pop}_{label}"
        print(f"\n{name}: {len(d):,} rows, {len(cols)} features, churn {d.is_churn.mean():.1%}")
        res = run_experiment(d[cols], d.is_churn, name, importance_models=imp,
                             large=True, importance_sample=50_000)
        all_cv.append(res["cv"])
        print(f"  done in {(time.time() - t0) / 60:.1f} min")

    print("\n" + summarize_cv(pd.concat(all_cv)).to_string())


if __name__ == "__main__":
    main()
