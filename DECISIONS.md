# Decision log

Running record of choices made after the proposal (Nov 8, 2026), why they were made,
and what they affect. Source material for the report's "Changes After Proposal" section.
Each entry: what changed, why, effect on results.

## 2026-12-03

### D1. Shared evaluation protocol for every dataset (`src/evaluate.py`)
- **What:** 80/20 stratified train/test split; stratified 5-fold CV on the 80%; majority-class
  baseline; logistic regression, random forest, LightGBM; class weights for imbalance.
- **Why:** The proposal compares datasets against each other, so they must be judged identically.
- **Addition vs proposal:** PR-AUC added next to ROC-AUC. ROC-AUC can look good on imbalanced
  data even when the model finds few churners; PR-AUC is sensitive to that.
- **Feature importance:** permutation importance (drop in test ROC-AUC when a column is shuffled),
  so importances are comparable across model types and datasets.

### D2. Netflix: confirmed the data is synthetic
- `avg_watch_time_per_day == watch_hours / (last_login_days + 1)` in 100% of rows.
- One fee per plan, near-uniform category shares, 0 missing cells, 50.3% churn.
- LightGBM reaches ROC-AUC 1.000; a depth-3 tree gets 89% accuracy. The label behaves like a rule.
- Extra run `netflix_no_derived` drops the derived column: results unchanged, so that column alone
  is not the explanation.
- **CS 210 bug quantified:** one-hot `customer_id` lowered RF accuracy from 97.9% to 95.6%.

### D3. Storage: SQLite only (no PostgreSQL)
- **Why:** The proposal said "SQLite/PostgreSQL". SQLite needs no server and is enough for a
  single-user project; the cleaned tables live in `data/churn.db`.

### D4. Telco cleaning
- 11 blank `TotalCharges`, all with tenure 0 (new customers) -> set to 0, not dropped.
- "No internet service" / "No phone service" mapped to "No" for add-on columns (same meaning
  for the add-on; avoids duplicate information with `InternetService`/`PhoneService`).
- `SeniorCitizen` 0/1 -> No/Yes so it is treated as categorical like the other yes/no fields.

### D5. KKBox: v2 files only, not the full 30 GB `user_logs.csv`
- **What:** Use `train_v2`, `members_v3`, `transactions_v2`, `user_logs_v2` (March 2017 logs).
- **Why:** Six days to the deadline; full logs cost ~30 GB disk + OneDrive sync + long processing.
  Transaction features carry most of the signal in KKBox; logs usually add a few AUC points.
- **Consequence:** Proposal promised fixed 7- and 30-day listening windows. With March-only logs,
  each user gets a window from Mar 1 up to the day before their own expiry date, so window length
  varies (recorded as a feature; listening normalized per observed day).
- **Leakage rule:** no information on or after a user's expiry date is used as a feature.

### D7. KKBox profile: `transactions_v2` alone is unusable for leak-free features
- 970,960 labeled users, churn rate 9.0% (real imbalance, vs 50.3% in Netflix).
- 74.8% of `transactions_v2` rows are dated March 2017, the same month the labeled memberships
  expire. Only 9.5% of labeled users have any transaction before March 1.
- **Leakage measured:** users with a March transaction churn 5.5%; users without one churn 80.9%.
  "No March transaction => churn" alone gives ROC-AUC 0.70. March transactions are mostly the
  renewals that *define* the label, so they cannot be features.
- **Consequence:** pre-March history (and each user's expiry date, needed to cut the March logs)
  must come from the original `transactions.csv` (Jan 2015 to Feb 28, 2017).
- Members quality: 88.7% of labeled users found in members; among them 55% have `bd` = 0 or out
  of range 10-80 and 54.8% missing gender -> treat age/gender as missing, not as values.

### D8. Added original `transactions.csv`; pre-March history now covers 99.7% of users
- `transactions.csv`: 21,547,746 rows, 2015-01-01 to 2017-02-28 (ends exactly at the prediction
  point). Read in 2M-row chunks, filtered to labeled users -> 15.1M rows.
- Combined with the pre-March rows of `transactions_v2`; 2,891 exact duplicates (overlap between
  the two files) removed. Result: 15,290,827 rows, saved to
  `data/processed/kkbox_transactions_pre_march.parquet`.
- Labeled users with pre-March history: 99.7% (was 9.5% with v2 alone).
- Expiry date known on Feb 28 (latest `membership_expire_date` before March): 89.1% of labeled
  users expire in March 2017 as expected; ~8% in April, ~1% already expired (Jan/Feb), rest later.
  Churn rate: 7.8% for March expirers vs 18.0% for the others.
- Quality: 0.40% of rows have expire date before transaction date (cancellations), 3.8%
  `payment_plan_days` = 0, 4.1% list price 0 (free/promo). Kept as real events, not errors.

### D9. Study population: March 2017 expirers (main) + all labeled users (sensitivity)
- **Decision:** main analysis (A) = labeled users whose latest expiry known on Feb 28 falls in
  March 2017. Sensitivity analysis (B) = all 970,960 labeled users, same features and models,
  to check the conclusions don't depend on the population choice.
- **Cutoff in B:** each user's expiry clamped to March: already expired -> Mar 1 (no March logs);
  March -> their expiry day; April+ -> Apr 1 (all of March). Feature `tx_days_to_expiry`
  (days from Mar 1 to expiry, can be negative) tells the model where the user stands.
  Users with no pre-March transaction (0.3%) only exist in B; cutoff Mar 1, transaction features missing.
- **Why:** matches the churn definition in the proposal (no renewal within 30 days of expiry) and
  gives every user a real March listening window before their expiry. Users expiring April+ or
  already expired have an unclear label meaning under that definition.
- **Cost:** drops 105,454 users (10.9%), who churn more (18.0%). Population churn rate is 7.8%.
  Results apply to "users at the end of a billing period in March 2017", not all users.

### D10. KKBox feature table built (`src/kkbox_features.py`)
- 970,960 users x 35 columns (16 tx_, 6 mem_, 10 log_ features + label + population flag);
  `data/processed/kkbox_features.parquet` and table `kkbox_features` in `data/churn.db`.
- Logs: 18,396,362 rows read in 3M-row chunks; 7,658,398 kept (labeled user, day < cutoff);
  1,958 `total_secs` values outside [0, 86400] clipped.
- **Deviation from proposal:** fixed 7/30-day windows replaced by "Mar 1 to cutoff" windows plus a
  last-7-days-before-cutoff window (D5); `log_window_days` records the length.
- Age missing for 64.6% of population A (invalid `bd` or no member record) -> left missing.
- **Leakage check:** single-feature ROC-AUC on population A; max 0.807
  (`tx_last_payment_method`), no feature near 1.0. Saved `results/kkbox_single_feature_auc.csv`.
- **Early finding (against the hypothesis so far):** pooled, listening features are near useless
  alone (AUC 0.50-0.52). Within each auto-renew group they work in the expected direction
  (less / older listening -> more churn): AUC 0.58-0.61 for manual renewers, 0.62-0.63 for
  auto-renewers. Pooling hides the effect (Simpson's-paradox-style masking). Billing behavior
  (auto-renew: 38.7% vs 3.5% churn; cancel on last transaction: 84.4% vs 7.1%) dominates.

### D11. KKBox modeling setup (`src/kkbox_models.py`)
- **Random forest capped for size:** 100 trees, each on a 20% bootstrap sample, min 20 rows per
  leaf (Netflix/Telco: 300 trees on full data). Full-size forests over 5 folds x 4 experiments
  would take hours on ~700k training rows. Logistic regression and LightGBM unchanged.
- **Permutation importance** on a stratified 50,000-row sample of the KKBox test set (speed).
- **Missing-value flags:** numeric imputer now adds a "was missing" indicator per column with gaps
  (e.g. age), because missingness itself can carry signal. No effect on Netflix/Telco (no gaps).
- **Ablation design:** members -> + transactions -> + logs on population A; identical folds across
  the three runs, so they are compared fold by fold.
- **Significance tests:** Nadeau & Bengio (2003) corrected resampled t-test on per-fold ROC-AUC,
  since a plain paired t-test on overlapping CV folds is overconfident.
- **Note on log loss:** class weighting shifts predicted probabilities upward, so log loss is
  worse than an unweighted model would give; ranking metrics (ROC-AUC, PR-AUC) are unaffected.

### D12. PCA (`src/pca.py`)
- Same encoding as the models, except numeric columns are standardized *before* imputation so
  "was missing" flags stay 0/1. First attempt standardized the flags; six identical flags for
  the 0.1% of users with no listening window became values ~30 and formed KKBox PC2 by
  themselves (artifact). Models unaffected (trees ignore scale; logistic regression regularized).
- KKBox PCA fit on a stratified 100,000-user sample of population A (dense matrix size).
- Separability = 5-fold CV ROC-AUC of logistic regression on PC1+PC2 only:
  Netflix 0.936, Telco 0.833, KKBox 0.763 (PC1-10: 0.959 / 0.838 / 0.859).
- Meaning of the axes: Netflix PC1 = watch time vs days since last login (the generating rule),
  PC2 = plan/fee (three bands). Telco PC1 = charges/tenure, PC2 = tenure vs month-to-month/fiber.
  KKBox PC1 = listening engagement, PC2 = billing pattern (many short plans vs long prepaid plans).
- Components for 80% of variance: Netflix 15, Telco 11, KKBox 11.

### D13. KKBox modeling results (full run, ~20 min)
- Population A, gradient boosting, CV ROC-AUC / PR-AUC: members 0.765 / 0.217 ->
  + transactions 0.907 / 0.647 -> + logs 0.918 / 0.664. Same pattern for all three models.
- Both ablation steps significant for every model (corrected t-test p <= 0.0012), but the logs
  step is small (+0.011 to +0.017 ROC-AUC) next to the transactions step (+0.14).
  With ~700k training rows and fold SD ~0.001, small gains are statistically significant;
  practical size should be judged from the gain itself.
- Best model on KKBox: LightGBM, significantly ahead of RF and logistic regression (A and B).
  On Telco: logistic regression ~ RF (p = 0.70), both ahead of untuned LightGBM.
- Top drivers (permutation importance, LightGBM, pop. A): last-transaction auto-renew (0.066),
  days since last listen (0.024), last-transaction cancel (0.024), list price, customer age in
  days since first transaction. Engagement recency is #2 once billing is in the model.
- Sensitivity (pop. B): ROC-AUC 0.925, same top features; `tx_days_to_expiry` rises to #2,
  as expected once non-March expirers are included. Conclusions unchanged.
- Reproducibility fix: the pre-March transaction table, first built ad hoc during profiling, is
  now `src/kkbox_prepare.py`; its output was verified identical (15,290,827 rows).

### D14. Common feature map + grouped importance (`src/drivers.py`)
- Every column of every dataset mapped to one of 8 concepts (commitment & billing, recency,
  engagement, tenure, price & spend, plan & services, demographics, other); the script asserts
  nothing is unmapped. Proposal listed 4 concepts (engagement, tenure, price, plan); commitment,
  recency, demographics and other were added because the results showed they matter or exist.
- **Method change vs single-column importance:** shuffle all columns of a concept together and
  measure the test ROC-AUC drop (grouped permutation importance). Single-column importance
  undercounts concepts built from correlated columns. Mean of LightGBM + RF x 5 shuffles;
  same 80/20 split as the main runs; KKBox test sample 50,000.
- Results (ROC-AUC lost):
  Netflix: engagement 0.318, recency 0.064, plan 0.038, commitment 0.017.
  Telco: commitment 0.102, plan & services 0.051, tenure 0.036, price 0.015.
  KKBox A: commitment & billing 0.248, price 0.024, engagement 0.020, tenure 0.015, recency 0.014.
  Demographics ~0 everywhere.
- **Caveats for the report:** (1) concepts differ in column count (KKBox commitment has 12), and
  bigger groups can carry more information; (2) correlated concepts share credit: KKBox recency
  is 0.025 under LightGBM but 0.004 under RF, which leans on engagement instead (0.025 vs 0.016),
  so engagement + recency should be read together (~0.03-0.04 combined, still far below
  commitment); (3) Telco has no usage data and Netflix no tenure, so "not in data" is a
  finding about what each dataset records, not about customers.

### D15. KKBox EDA figures (`src/kkbox_eda.py`)
- Churn rate by billing behaviour (pop. A): auto-renew off 38.7% vs on 3.5%; cancelled on last
  transaction 84.4% vs 7.1%; plan length 8-30 days 5.8% vs 90+ days 83.0% (n=20,466) and 1-7 days
  85.0% (n=655); payment method ranges 1.0% to 35.3%. Groups under 100 users dropped (one
  "0-day plan" user showed 100%).
- Masking figure: quintiles of listening computed on all users, churn rate plotted per auto-renew
  group (log scale). Manual renewers: active-share Q1 76.1% -> Q5 30.6%; days-since-last Q2 31.5%
  -> Q5 75.7%. Auto-renewers: 1.8%-8.1%. The pooled line is nearly flat.
- Caveat: curves are not perfectly monotonic (e.g. auto-renewers' least-active quintile 8.1%
  vs 1.9-2.7% for the rest; Q1 of days-since-last above Q2). Ties in the listening variables are
  broken arbitrarily when forming quintiles.

### D16. Retention list / decision layer (`src/retention.py`)
- LightGBM refit on pop. A training 80%, scored on the 173,102 held-out users (7.8% churn).
- **Gains:** the rule "contact everyone with auto-renew off" contacts 12% and reaches 60% of
  churners; the model with the same budget reaches 72%. Model's top 8.5% has precision 58%.
- **Net value is built on assumptions, not data** (no costs or offer outcomes in the dataset):
  saved customer = 6 x median monthly price (129) = 774; offer = 1/3 month = 43; 25% of contacted
  churners saved. Best: contact the top 8.5% -> net ~1.02M price units, vs ~0.67M for the rule
  and -4.8M for contacting everyone.
- Sensitivity (9 combinations of save rate 10/25/50% x offer cost 1/6, 1/3, 2/3 month): the model
  beats the rule in every case; at 10% save rate and 2/3-month offer no campaign pays
  (break-even precision > 100%). `results/retention_sensitivity.csv`.
- `results/retention_list_top1000.csv`: top-1,000 risk users (anonymized KKBox IDs) with
  probability, auto-renew, cancel flag, days since last listen.

### Cut from the proposal
- **Netflix app reviews / VADER / TF-IDF:** marked optional in the proposal; not done. Reviews
  cannot be linked to customers, so they could only support explanation, not prediction.
  Time went to leakage-free KKBox features instead.
- **PostgreSQL:** SQLite only (D3).

### D6. Data folder inside the project
- `data/` (raw, processed, churn.db) lives in the project folder at the user's request; excluded
  from git via `.gitignore`. OneDrive will sync ~2-3 GB.
