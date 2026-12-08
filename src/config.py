import numpy as np
import os
from pathlib import Path

from models.tree_models import (
    train_random_forest,
    train_decision_tree,
    train_xgboost,
)
from models.prob_models import train_naive_bayes
from models.linear_models import train_svm
from models.nn_models import train_nn
from models.common import TrainingFunction


# Folder that holds campaign_data.csv and next_campaign.csv.
# Override without touching the code:  export AIP_DATA_DIR="/your/folder"
DATA_DIR = os.environ.get("AIP_DATA_DIR", "path/to/dataset")

TRAIN_FILE = "campaign_data.csv"
DEPLOY_FILE = "next_campaign.csv"

COST_PER_EMAIL = 3.50  # cost per email sent
# average customer spend per visit
SPEND_PER_VISIT = 93.0
MARGIN = 0.30  # gross profit margin
# value per store visit = 28
VALUE_PER_VISIT = SPEND_PER_VISIT * MARGIN
# break-even increment = 12.5pp
BREAKEVEN_PP = COST_PER_EMAIL / VALUE_PER_VISIT * 100

NUM_COLS = ["recency", "purchase", "age", "satisfaction_score", "spend"]
BIN_COLS = [
    "mens",
    "womens",
    "new_customer",
    "dependent",
    "account",
    "employed",
    "phone",
    "payment_card",
]

# I really don't like this, but I can't think of anything better
CAT_INFO = [
    {
        "name": "zip_area",
        "dummy": "Unknown"
    },
    {
        "name": "channel",
        "comb": "Multichannel"
    },
    {
        "name": "delivery",
        "comb": "multiple",
    },
    {
        "name": "marriage",
        "dummy": "other"
    },
    {
        "name": "email_segment",
        "dummy": "No E-Mail"
    }
]
CAT_COLS = [col["name"] for col in CAT_INFO]


# purchase_segment bands, used to rebuild the ordinal from the purchase amount
SEG_BINS = [0, 100, 200, 350, 500, 750, 1000, np.inf]


# Feature masks for modelling.
EXCLUDEABLE_FEATURES = {
    "identifiers": ["Customer_ID"],
    # "covariate": ["email_segment"],
    "zero_variance": ["account"],
    "target": ["spend", "visit"],
    # "median_imputed": ["age", "recency", "satisfaction_score"],
    # "missing_flags": [
    #     "age_missing",
    #     "recency_missing",
    #     "satisfaction_missing"
    # ],
    "coarse": ["purchase_segment_ord"]
}


EVAL_MODELS: dict[str, tuple[TrainingFunction, dict | list]] = {
    "nn": (
        train_nn,
        {
            "width": [32, 64, 128],
            "n_layers": [2, 3, 4],
            "lr": [0.0001, 0.001, 0.005],
            "epochs": [50, 100],
            "batch_size": [32, 64, 128],
            "l2_lambda": [0.00001, 0.0001, 0.001]

        }
    ),
    "random_forest": (
        train_random_forest,
        {
            "n_estimators": list(range(100, 251, 25)),
            "min_samples_split": [2, 5, 10, 15, 20],
        },
    ),
    "decision_tree": (
        train_decision_tree,
        {
            "min_samples_split": [2, 5, 10, 15, 20],
        },
    ),
    # "xg_boost": (
    #     train_xgboost,
    #     {
    #         "n_estimators": list(range(100, 251, 25)),
    #         "learning_rate": [0.001, 0.01, 0.05, 0.1],
    #     },
    # ),
    "naive_bayes": (train_naive_bayes, {}),
    "svm": (
        train_svm,
        [
            {
                "kernel": ["rbf", "linear", "sigmoid"],
                "class_weight": ["balanced"],
                "C": [0.01, 0.05, 0.1, 0.5]
            },
            {
                "kernel": ["poly"],
                "degree": [2, 3, 4, 5],
                "class_weight": ["balanced"],
                "C": [0.01, 0.05, 0.1, 0.5]
            }]
    )

}

RESULTS_DIR = Path(__file__).parent.parent / "results"
SAMPLING_OPTS = ["oversampling", "undersampling", None]
