"""Paths and constants shared by every script.

Data lives in <project>/data by default (raw/ = downloads, processed/ = features, churn.db).
Override with the CHURN_DATA_DIR environment variable.
"""
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # scripts save figures to files; no GUI window

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("CHURN_DATA_DIR", PROJECT_DIR / "data"))
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
DB_PATH = DATA_DIR / "churn.db"

RESULTS_DIR = PROJECT_DIR / "results"
FIG_DIR = RESULTS_DIR / "figures"

RANDOM_STATE = 439
N_FOLDS = 5
TEST_SIZE = 0.2

for d in (PROCESSED_DIR, RESULTS_DIR, FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)
