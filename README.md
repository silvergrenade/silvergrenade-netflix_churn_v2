# Churn Prediction v2: From Synthetic to Real Subscription Data

CS 439 (Fall 2026) final project by Joel Mensah. It compares churn drivers across a synthetic Netflix
table, KKBox (WSDM Cup 2018, music streaming) and IBM Telco. It follows up on my CS 210 project
(https://github.com/silvergrenade/netflix_churn). The final report is submitted separately on Codebench.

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
results/               every number and figure in the report (<dataset>_cv / _test / _importance CSVs,
                       *_run.log console logs, figures/)
DECISIONS.md           numbered design decisions (D1-D16) and deviations from the proposal
```

## Environment

- Tested with Python 3.14 on Windows 11, 16 GB RAM. Any Python 3.11 or newer should work.
- Install the packages with `pip install -r requirements.txt`. The tested versions were pandas 3.0.3,
  numpy 2.5.0, scikit-learn 1.9.1, scipy 1.18.1, lightgbm 4.7.0, matplotlib 3.11.2, seaborn 0.13.2
  and pyarrow 26.0.1.
- No API keys or internet access are needed once the data is downloaded.
- Disk: about 3.5 GB for the extracted KKBox files and about 1 GB for intermediate files.

## Data (not in this repository)

The data is not committed. The KKBox files total 3.5 GB, and the competition rules do not allow
redistribution. Download the three datasets and place them as shown:

| Dataset | Download from | Put here |
|---|---|---|
| Netflix Customer Churn (synthetic, 0.5 MB) | https://www.kaggle.com/datasets/abdulwadood11220/netflix-customer-churn-dataset | `data/raw/netflix/netflix_customer_churn.csv` |
| IBM Telco Customer Churn (1 MB) | https://www.kaggle.com/datasets/blastchar/telco-customer-churn | `data/raw/telco/WA_Fn-UseC_-Telco-Customer-Churn.csv` |
| KKBox Churn Prediction Challenge (3.5 GB extracted) | https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge/data (sign in and accept the competition rules) | `data/raw/kkbox/` |

KKBox needs five files, each a `.7z` archive on Kaggle. Extract them with 7-Zip:
`members_v3.csv`, `train_v2.csv`, `transactions.csv`, `transactions_v2.csv` and `user_logs_v2.csv`.
The large `user_logs.csv` (about 30 GB) is **not** needed. The same KKBox data is mirrored at
https://data.mendeley.com/datasets/mv3f8bdrvy/1.

```
data/raw/netflix/netflix_customer_churn.csv
data/raw/telco/WA_Fn-UseC_-Telco-Customer-Churn.csv
data/raw/kkbox/{members_v3,train_v2,transactions,transactions_v2,user_logs_v2}.csv
```

The scripts create `data/processed/` (Parquet) and `data/churn.db` (SQLite) themselves.

## Run

Run the scripts from `src/` in this order. Each step reads the outputs of the steps before it. The
times are for the machine above. The whole pipeline takes about 35 minutes.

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

For a quick check without the 20-minute KKBox model run, use `python kkbox_models.py --sample 50000`.
This runs the same code on a 50,000-user sample per population. It writes `kkbox_sample_*` files, so the
full results are not overwritten.

## Checking the output

Every script writes to `results/`. The committed `results/` folder holds the outputs that the report
quotes, so a rerun can be compared file by file. All random seeds are fixed (`RANDOM_STATE = 439` in
`config.py`), so a rerun should reproduce these numbers:

- `summary_by_dataset.csv`: best test ROC-AUC is 1.000 for Netflix, 0.854 for Telco and 0.919 for KKBox A.
- `significance_ablation.csv`: LightGBM CV ROC-AUC rises from 0.765 to 0.907 to 0.918.
- `driver_concepts.csv`, `pca_summary.csv` and `retention_value.csv`: the numbers in report Sections
  5.3, 5.6 and 5.7.
