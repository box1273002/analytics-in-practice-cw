# IB9BW0 Analytics in Practice | Phase 1: Data Understanding and Cleaning
#
# Input:  campaign_data.csv (52,000 x 21), next_campaign.csv (12,000 x 20)
# Output: audit printed to stdout only; no files are written; returns two
#         cleaned DataFrames.
#
# Path: set the AIP_DATA_DIR environment variable to the folder holding the two
#       CSV files, or replace the placeholder below. Nothing else needs
#       editing.

import os
import torch

import pandas as pd
from data_cleaning import clean
from inspect_data import inspect_data
import config as cfg
from feature_extraction import extract_features, extract_labels
from sampling import split_data, balance_data
from finetuning import finetune_hyperparams, EVAL_MODELS


# ----------------------------------------------------------------
# Data Loading
# ----------------------------------------------------------------
def check_data_dir():
    """
    Fail early with an actionable message instead of a bare FileNotFoundError.
    """
    missing = [
        f
        for f in (cfg.TRAIN_FILE, cfg.DEPLOY_FILE)
        if not os.path.isfile(os.path.join(cfg.DATA_DIR, f))
    ]
    if missing:
        raise FileNotFoundError(
            f"Could not find {', '.join(missing)} in DATA_DIR = {
                cfg.DATA_DIR!r}.\n"
            f"Set the environment variable AIP_DATA_DIR to the folder that holds "
            f"campaign_data.csv and next_campaign.csv, e.g.\n"
            f'    export AIP_DATA_DIR="path/to/dataset"'
        )


def load(name):
    """
    Read a CSV with an explicit definition of missing.

    keep_default_na=False stops pandas from turning 'None'/'NA' into NaN;
    na_values=[""] declares that only blank cells count as missing.
    The dataset contains no pseudo-missing codes, but this makes the check
    explicit rather than assumed.
    """
    return pd.read_csv(
        os.path.join(cfg.DATA_DIR, name), keep_default_na=False, na_values=[""]
    )


# ----------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------
def main():
    check_data_dir()
    raw_train = load(cfg.TRAIN_FILE)
    raw_deploy = load(cfg.DEPLOY_FILE)
    inspect_data(raw_train, raw_deploy)

    train_clean, log = clean(raw_train)
    deploy_clean, _ = clean(raw_deploy)
    print("\n--- Cleaning log ---")
    for step, col, why in log:
        print(f"  {step:18} {col:20} {why}")

    train_feat = extract_features(train_clean)
    train_labels = extract_labels(train_clean)

    train_data, test_data, eval_data = split_data(
        train_feat, train_labels)

    X_train, y_train = train_data
    X_balanced, y_balanced = balance_data(X_train, y_train, "oversampling")
    train_func, params = EVAL_MODELS["random_forest"]
    X_test, y_test = test_data

    finetune_hyperparams(X_balanced, X_test, y_balanced,
                         y_test, train_func, params, "f1")

    # for method in cfg.SAMPLING_OPTS:
    #     X_balanced, y_balanced = balance_data(X_train, y_train, method)
    #
    #     train_models(X_balanced, y_balanced,
    #                  {"sampling_method": method})
    #
    # X_test, y_test = test_data
    # evaluate_models(X_test, y_test)

    return train_clean, deploy_clean


if __name__ == "__main__":
    train_clean, deploy_clean = main()
