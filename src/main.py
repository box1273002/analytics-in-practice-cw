# IB9BW0 Analytics in Practice | Phase 1: Data Understanding and Cleaning
#
# Input:  campaign_data.csv (52,000 x 21), next_campaign.csv (12,000 x 20)
# Output: audit printed to stdout only; no files are written; returns two cleaned DataFrames.
#
# Path: set the AIP_DATA_DIR environment variable to the folder holding the two
#       CSV files, or replace the placeholder below. Nothing else needs editing.

import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from data_cleaning import clean
from inspect_data import inspect_data
from config import *


# ----------------------------------------------------------------
# 2. Load and inspect
# ----------------------------------------------------------------
def check_data_dir():
    """Fail early with an actionable message instead of a bare FileNotFoundError."""
    missing = [
        f
        for f in (TRAIN_FILE, DEPLOY_FILE)
        if not os.path.isfile(os.path.join(DATA_DIR, f))
    ]
    if missing:
        raise FileNotFoundError(
            f"Could not find {', '.join(missing)} in DATA_DIR = {DATA_DIR!r}.\n"
            f"Set the environment variable AIP_DATA_DIR to the folder that holds "
            f"campaign_data.csv and next_campaign.csv, e.g.\n"
            f'    export AIP_DATA_DIR="path/to/dataset"'
        )


def load(name):
    """Read a CSV with an explicit definition of missing.

    keep_default_na=False stops pandas from turning 'None'/'NA' into NaN;
    na_values=[""] declares that only blank cells count as missing.
    The dataset contains no pseudo-missing codes, but this makes the check
    explicit rather than assumed.
    """
    return pd.read_csv(
        os.path.join(DATA_DIR, name), keep_default_na=False, na_values=[""]
    )




# ----------------------------------------------------------------
# 5. Pipeline
# ----------------------------------------------------------------
def main():
    check_data_dir()
    raw_train = load(TRAIN_FILE)
    raw_deploy = load(DEPLOY_FILE)
    inspect_data(raw_train,raw_deploy)


    train_clean, _, log1 = clean(raw_train)
    deploy_clean, _, log2 = clean(raw_deploy)

    print("\n--- Cleaning log ---")
    for step, col, why in log1:
        print(f"  {step:18} {col:20} {why}")

    print(f"\ncleaned: {train_clean.shape} and {deploy_clean.shape}")
    print(
        "missing kept by design: recency",
        int(train_clean["recency"].isna().sum()),
        "| age",
        int(train_clean["age"].isna().sum()),
        "| satisfaction",
        int(train_clean["satisfaction_score"].isna().sum()),
    )

    # Feature set for modelling: no ID, no purchase_segment_ord (redundant),
    # no email_segment (that is the treatment, not a covariate)
    print(f"\nmodel features ({len(MODEL_FEATURES)}):", MODEL_FEATURES)
    print(
        "held out: Customer_ID (submission), purchase_segment_ord (report), email_segment (treatment)"
    )

    return train_clean, deploy_clean


if __name__ == "__main__":
    train_clean, deploy_clean = main()
