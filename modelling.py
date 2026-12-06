from pathlib import Path
import pandas as pd
import numpy as np

# ----------------------------------------------------------------
# 1. Data Loading
# ----------------------------------------------------------------


def load_data(
    path: Path
) -> pd.DataFrame:
    """
    Reads raw data from the specificed path as a dataframe.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"File not found at {path}"
        )
    return pd.read_csv(
        path, keep_default_na=False, na_values=[""]
    )

# ----------------------------------------------------------------
# 1. Data Loading
# ----------------------------------------------------------------


def parse_segment(
    df: pd.DataFrame,
    seg_bins: list[float]
) -> pd.Series:
    """
    purchase_segment -> ordinal 1..7; falls back to the band implied
    by the amount.

    Labels in the file look like '3) 200 - 350', so the leading index is parsed
    rather than matching the range text ('7) 1,000 +' also carries a thousands
    separator and a space).
    """
    ord_seg = (
        df["purchase_segment"].str.extract(
            r"^\s*(\d)\)", expand=False).astype("float")
    )

    rebuilt = pd.Series(
        pd.cut(
            df["purchase"],
            bins=seg_bins,
            labels=False,
            right=False,
        )
    ) + 1
    return ord_seg.fillna(rebuilt).astype("Int64")


# ----------------------------------------------------------------
# 2. Data Cleaning
# ----------------------------------------------------------------
LogEntry = tuple[str, str, str]

# 2.1 MISSING VALUES


def handle_missing_recency(
    df: pd.DataFrame,
    logs: list[LogEntry]
) -> pd.DataFrame:
    """
    recency: missing group is 25.7% high band (observed 11.7%), visit 30.6% vs
        15.3% Zero-filling would read as 'bought this month' (the opposite
        direction); median-filling would read as an average customer.
    """
    df = df.copy()
    logs.append((
        "keep-nan",
        "recency",
        "Missing concentrated in high-value customers."
    ))
    return df


def handle_missing_ages(
    df: pd.DataFrame,
    logs: list[LogEntry]
) -> pd.DataFrame:
    """
    age: 86.1% of missing rows are new customers (overall 48.8%) - incomplete
        profiles.
    """
    df = df.copy()
    df["age_missing"] = df["age"].isna().astype(int)
    logs.append(
        (
            "keep-nan",
            "age",
            "Structural missingness: new customers with incomplete profiles.",
        )
    )
    return df


def handle_missing_satisfacation(
    df: pd.DataFrame,
    logs: list[LogEntry]
) -> pd.DataFrame:
    """
    satisfaction_score: 59.8% missing = survey non-response; imputation invents
        an attitude.
    """
    df = df.copy()
    df["satisfaction_missing"] = df["satisfaction_score"].isna().astype(int)

    logs.append(
        (
            "keep-nan",
            "satisfaction_score",
            "survey non-response; imputation invents an attitude.",
        )
    )
    return df


def handle_missing_categories(
    df: pd.DataFrame,
    logs: list[LogEntry]
) -> pd.DataFrame:
    """
    zip_area / channel: 1.5% missing, but the missing group visits 26% vs 16%
        An explicit unknown level is kept instead of the mode
    """
    df = df.copy()
    for c in ["zip_area", "channel"]:
        df[c] = df[c].fillna("Unknown")
        logs.append(
            (
                "unknown-level",
                c,
                "missing group visits 26% vs 16%; blank is a valid level",
            )
        )
    return df


def handle_missing_data(
    df: pd.DataFrame,
    logs: list[tuple[str, str, str]]
) -> pd.DataFrame:
    df = df.copy()
    df = handle_missing_recency(df, logs)
    df = handle_missing_ages(df, logs)
    df = handle_missing_satisfacation(df, logs)
    df = handle_missing_categories(df, logs)
    return df

# 2.2 CATEGORICAL DATA


def handle_purchase_segment(
    df: pd.DataFrame,
    logs: list[LogEntry],
) -> pd.DataFrame:
    """
    Redundancy: purchase_segment is a coarse copy of purchase, and its label is
    missing for some rows while the amount is always present.
    Keep the continuous purchase; rebuild an ordinal for reporting only
    """
    df = df.copy()
    df = df.drop(columns=["purchase_segment"])
    logs.append(
        (
            "delete",
            "purchase_segment",
            "coarse copy of purchase; ordinal rebuilt for reporting only",
        )
    )
    return df


def handle_numeric_categories(
    df: pd.DataFrame,
    cat_mappings: dict[str, dict[int, str]],
    logs: list[LogEntry]
) -> pd.DataFrame:
    """
    Convert numeric codes to categorical columns.
    """
    df = df.copy()
    for c in ["delivery", "marriage"]:
        lookup = cat_mappings[c]
        df[c] = df[c].map(lambda key: lookup[key]).astype("category")

        logs.append(
            (
                "measurement-level",
                c,
                "numeric codes are categories; codes  is meaningless",
            )
        )
    return df


def clean(
    df: pd.DataFrame,
    cat_cols: list[str],
    cat_mappings: dict[str, dict[int, str]],
) -> tuple[pd.DataFrame, list[LogEntry]]:
    """Apply the cleaning decisions.

    No value is invented for a missing cell, except an explicit 'Unknown'
    level for the two nominal variables where the blank is a real signal.
    """
    logs = []
    df = df.copy()

    df = handle_missing_data(df, logs)
    df = handle_purchase_segment(df, logs)
    df = handle_numeric_categories(df, cat_mappings, logs)

    # Nominal categories declared explicitly
    for c in cat_cols:
        df[c] = df[c].astype("category")

    return df, logs


# ----------------------------------------------------------------
# X. Pipeline
# ----------------------------------------------------------------
TRAIN_FILE = Path.cwd() / "campaign_data.csv"
DEPLOY_FILE = Path.cwd() / "next_campaign.csv"
CATEGORY_MAPPINGS = {
    "delivery": {1: "home", 2: "work", 3: "multiple"},
    "marriage": {
        1: "married",
        2: "single",
        0: "other",
    },
}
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


def main():
    raw_train = load_data(TRAIN_FILE)
    raw_deploy = load_data(DEPLOY_FILE)
    train_clean, log = clean(raw_train, CAT_COLS, CATEGORY_MAPPINGS)
    deploy_clean, _ = clean(raw_deploy, CAT_COLS, CATEGORY_MAPPINGS)
    print("\n--- Cleaning log ---")
    for step, col, why in log:
        print(f"  {step:18} {col:20} {why}")


if __name__ == "__main__":
    main()
