# Churn Prediction v2: From Synthetic to Real Subscription Data

CS 439 (Fall 2026) final project. Compares churn drivers across a synthetic Netflix
table, KKBox (WSDM Cup 2018, music streaming) and IBM Telco.

## Layout

```
src/
  config.py            paths + constants (data dir: ./data, override with CHURN_DATA_DIR)
  evaluate.py          shared protocol: 80/20 split, stratified 5-fold CV, metrics, permutation importance
  netflix_baseline.py  CS 210 rebuild without customer_id + synthetic-data checks
  telco.py             IBM Telco cleaning + models
  kkbox_prepare.py     chunked read of transactions, pre-March filter
  kkbox_features.py    members / transactions / listening-log features, leak-free cutoff
  kkbox_models.py      ablation + sensitivity runs
  compare.py           corrected resampled t-tests, summary table
  pca.py               PCA separability + figures
  drivers.py           common feature map + grouped permutation importance
  kkbox_eda.py         KKBox churn-rate plots (billing; listening x auto-renew)
  retention.py         decision layer: gains, net value under stated assumptions, top-1000 list
results/               metrics CSVs (<dataset>_cv / _test / _importance) and figures/
```

## Data (git-ignored; download separately)

```
data/raw/netflix/netflix_customer_churn.csv   (from the CS 210 repo)
data/raw/telco/WA_Fn-UseC_-Telco-Customer-Churn.csv
data/raw/kkbox/*.csv                          (extracted from the Kaggle .7z files)
data/churn.db                                 SQLite copy of every cleaned table
```

## Run

```
pip install -r requirements.txt
cd src
python netflix_baseline.py   # ~1 min
python telco.py              # ~1 min
python kkbox_prepare.py      # ~2 min: 21.5M transaction rows -> pre-March table
python kkbox_features.py     # ~3 min: one leak-free row per user
python kkbox_models.py       # ~20 min: ablation (pop. A) + sensitivity (pop. B)
python compare.py            # significance tests + cross-dataset summary
python pca.py                # ~2 min: PCA figures
python drivers.py            # ~5 min: cross-dataset concept importance
python kkbox_eda.py          # KKBox churn-rate figures
python retention.py          # ~2 min: gains curve + cost-based retention list
```

Decisions and deviations from the proposal are logged in `DECISIONS.md`.
