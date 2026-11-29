import config as cfg
import pandas as pd

# ----------------------------------------------------------------
# Missing Values
# ----------------------------------------------------------------


def handle_missing_recency(
    df: pd.DataFrame, logs: list[tuple[str, str, str]]
) -> tuple[pd.DataFrame, list[tuple[str, str, str]]]:
    """
    recency: missing group is 25.7% high band (observed 11.7%), visit 30.6% vs 15.3%
       Zero-filling would read as 'bought this month' (the opposite direction);
       median-filling would read as an average customer.
       Median filling used as there isn't a better solution. (Performance to be assessed
       with and without this feature)
    """
    df = df.copy()
    df["recency_missing"] = df["recency"].isna().astype(int)
    df["recency"] = df["recency"].fillna(df["recency"].median())
    logs.append(
        (
            "median-imputation",
            "recency",
            "Missing concentrated in high-value customers, consider dropping feature.",
        )
    )
    return (df, logs)


def handle_missing_ages(
    df: pd.DataFrame, logs: list[tuple[str, str, str]]
) -> tuple[pd.DataFrame, list[tuple[str, str, str]]]:
    """
    age: 86.1% of missing rows are new customers (overall 48.8%) - incomplete profiles
    Median imputation consider dropping feature.
    """
    df = df.copy()
    df["age_missing"] = df["age"].isna().astype(int)
    df["age"] = df["age"].fillna(df["age"].median())
    logs.append(
        (
            "median-imputation",
            "age",
            "Structural missingness: new customers with incomplete profiles consider dropping feature.",
        )
    )
    return (df, logs)


def handle_missing_satisfacation(
    df: pd.DataFrame, logs: list[tuple[str, str, str]]
) -> tuple[pd.DataFrame, list[tuple[str, str, str]]]:
    """
    satisfaction_score: 59.8% missing = survey non-response; imputation invents an attitude.
    Consider dropping feature.
    """
    df = df.copy()
    df["satisfaction_missing"] = df["satisfaction_score"].isna().astype(int)
    df["satisfaction_score"] = df["satisfaction_score"].fillna(
        df["satisfaction_score"].median()
    )
    logs.append(
        (
            "median-imputation",
            "satisfaction_score",
            "survey non-response; imputation invents an attitude consider dropping feature",
        )
    )
    return (df, logs)


def handle_missing_categories(
    df: pd.DataFrame, logs: list[tuple[str, str, str]]
) -> tuple[pd.DataFrame, list[tuple[str, str, str]]]:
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
    return (df, logs)


def handle_missing_data(
    df: pd.DataFrame, logs: list[tuple[str, str, str]]
) -> tuple[pd.DataFrame, list[tuple[str, str, str]]]:
    df = df.copy()
    df, log = handle_missing_recency(df, logs)
    df, log = handle_missing_ages(df, log)
    df, log = handle_missing_satisfacation(df, log)
    df, log = handle_missing_categories(df, log)
    return (df, log)


# ----------------------------------------------------------------
# Dropping Columns
# ----------------------------------------------------------------


def handle_zero_variance(
    df: pd.DataFrame, logs: list[tuple[str, str, str]]
) -> tuple[pd.DataFrame, list[tuple[str, str, str]]]:
    """
    Zero variance: account is 1 for every customer
    """
    df = df.copy()
    if df["account"].nunique(dropna=False) == 1:
        df = df.drop(columns=["account"])
        logs.append(
            ("delete", "account", "zero variance: every customer has an account")
        )
    return (df, logs)


def handle_target_leakage(
    df: pd.DataFrame, logs: list[tuple[str, str, str]]
) -> tuple[pd.DataFrame, list[tuple[str, str, str]]]:
    """
    Target leakage: spend is recorded after the campaign; spend>0 implies visit
    """
    df = df.copy()
    if "spend" in df.columns:
        df = df.drop(columns=["spend"])
        logs.append(("delete", "spend", "post-outcome variable: spend>0 implies visit"))
    return (df, logs)


def parse_segment(df):
    """
    purchase_segment -> ordinal 1..7; falls back to the band implied by the amount.

    Labels in the file look like '3) 200 - 350', so the leading index is parsed
    rather than matching the range text ('7) 1,000 +' also carries a thousands
    separator and a space).
    """
    ord_seg = (
        df["purchase_segment"].str.extract(r"^\s*(\d)\)", expand=False).astype("float")
    )

    rebuilt = (
        pd.cut(
            df["purchase"],
            bins=cfg.SEG_BINS,
            labels=False,
            right=False,
        )
        + 1
    )
    return ord_seg.fillna(rebuilt).astype("Int64")


def handle_purchase_segment(
    df: pd.DataFrame, logs: list[tuple[str, str, str]]
) -> tuple[pd.DataFrame, list[tuple[str, str, str]]]:
    """
    Redundancy: purchase_segment is a coarse copy of purchase, and its label is
    missing for some rows while the amount is always present.
    Keep the continuous purchase; rebuild an ordinal for reporting only
    """
    df = df.copy()
    df["purchase_segment_ord"] = parse_segment(df)
    df = df.drop(columns=["purchase_segment"])
    logs.append(
        (
            "delete",
            "purchase_segment",
            "coarse copy of purchase; ordinal rebuilt for reporting only",
        )
    )
    return (df, logs)


def handle_ordinal_categories(
    df: pd.DataFrame, logs: list[tuple[str, str, str]]
) -> tuple[pd.DataFrame, list[tuple[str, str, str]]]:
    """
    Convert numeric codes to categorical columns.
    """
    df = df.copy()
    cat_lookup = {
        "delivery": {1: "home", 2: "work", 3: "multiple"},
        "marriage": {
            1: "married",
            2: "single",
            0: "other",
        },
    }
    for c in ["delivery", "marriage"]:
        lookup = cat_lookup[c]
        df[c] = df[c].map(lookup).astype("category")

        logs.append(
            (
                "measurement-level",
                c,
                "numeric codes are categories; codes  is meaningless",
            )
        )
    return (df, logs)




def clean(df):
    """Apply the cleaning decisions.

    No value is invented for a missing cell, except an explicit 'Unknown'
    level for the two nominal variables where the blank is a real signal.
    """
    log = []
    df = df.copy()
    ids = df.pop("Customer_ID")

    df, log = handle_missing_data(df, log)
    df, log = handle_zero_variance(df, log)
    df, log = handle_target_leakage(df, log)
    df, log = handle_purchase_segment(df, log)
    df, log = handle_ordinal_categories(df, log)

    # Nominal categories declared explicitly
    for c in cfg.CAT_COLS + ["email_segment"]:
        df[c] = df[c].astype("category")

    return df, ids, log
