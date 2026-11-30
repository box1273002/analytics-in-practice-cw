import numpy as np
import os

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
    "covariate": ["email_segment"],
    "zero_variance": ["account"],
    "target": ["spend", "visit"],
    "median_imputed": ["age", "recency", "satisfaction_score"],
    "missing_flags": ["age_missing", "recency_missing", "satisfaction_missing"],
    "coarse": ["purchase_segment_ord"]
}


