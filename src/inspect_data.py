
import pandas as pd
import numpy as np

from data_cleaning import parse_segment
import config as cfg
from sklearn.metrics import roc_auc_score


def overview(df, name):
    """Raw-text overview: shape, sample rows, per-column cardinality and missingness.

    Built on the text-level frame, because df.info() would report all 21
    columns as str and say nothing about how values are actually encoded.
    """
    print(f"\n=== {name} ===")
    print(f"shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(df.head(3).to_string())

    rows = []
    for c in df.columns:
        s = df[c]
        m = s.isna()
        top = s[~m].value_counts().head(3)
        rows.append(
            {
                "column": c,
                "dtype": str(s.dtype),
                # 1 = zero variance, n = identifier
                "n_unique": int(s.nunique(dropna=True)),
                "n_missing": int(m.sum()),
                "pct_missing": round(m.mean() * 100, 1),
                "top_3_values": " | ".join(f"{k}({v:,})" for k, v in top.items()),
            }
        )
    info = pd.DataFrame(rows).set_index("column")
    print("\n--- Column overview ---")
    print(info.to_string(max_colwidth=40))
    return info


def numeric_summary(df, cols):
    """Numeric summary with p01/p99, 3*IQR fences and skew.

    Quantiles rather than min/max characterise the tails; skew decides whether
    a log transform or a tree-based model is needed later.
    """
    num = df[cols].apply(pd.to_numeric, errors="coerce")
    q1, q3 = num.quantile(0.25), num.quantile(0.75)
    iqr = q3 - q1
    out = pd.DataFrame(
        {
            "n": num.notna().sum(),
            "mean": num.mean().round(2),
            "sd": num.std().round(2),
            "min": num.min(),
            "p01": num.quantile(0.01).round(2),
            "median": num.median(),
            "p99": num.quantile(0.99).round(2),
            "max": num.max(),
            "skew": num.skew().round(2),
            "n_far_3iqr": ((num < q1 - 3 * iqr) | (num > q3 + 3 * iqr)).sum(),
        }
    )
    print("\n--- Numeric summary ---")
    print(out.to_string())
    return out


# ----------------------------------------------------------------
# 3. Quality diagnostics
# ----------------------------------------------------------------


def segment_consistency(df):
    """Cross-check the segment label against the band implied by the amount."""
    lbl = (
        df["purchase_segment"].str.extract(
            r"^\s*(\d)\)", expand=False).astype("float")
    )
    reb = (
        pd.cut(
            pd.to_numeric(df["purchase"], errors="coerce"),
            bins=cfg.SEG_BINS,
            labels=False,
            right=False,
        )
        + 1
    )
    both = lbl.notna() & reb.notna()
    return {
        "checked": int(both.sum()),
        "mismatch": int((lbl[both] != reb[both]).sum()),
        "label_missing": int(lbl.isna().sum()),
    }


def smd(x, flag):
    """Standardised mean difference: (mean | missing - mean | observed) / overall SD.

    |SMD| < 0.1 is conventionally read as missing-at-random; above 0.1 the
    missingness is related to customer attributes rather than to chance.
    """
    x = pd.to_numeric(x, errors="coerce")
    sd = x.std()
    if not sd or np.isnan(sd):
        return np.nan
    return (x[flag].mean() - x[~flag].mean()) / sd


def missing_profile(df):
    """
    Missingness profile: the evidence behind impute / keep-NaN decisions.

    Each row carries its own observed-group reference, so the table is
    self-contained and no reference value is hard-coded.
    Must run before clean(), which drops spend.
    """
    y = df["visit"].astype(int)
    seg = parse_segment(df).astype(float)
    purchase = pd.to_numeric(df["purchase"], errors="coerce")
    spend = pd.to_numeric(df["spend"], errors="coerce")
    new = df["new_customer"].astype(float)
    rows = []
    for c in ["satisfaction_score", "recency", "age", "zip_area", "channel"]:
        m = df[c].isna()
        rows.append(
            {
                "column": c,
                "n_missing": int(m.sum()),
                "pct": round(m.mean() * 100, 1),
                "visit_missing": round(y[m].mean() * 100, 1),
                "visit_observed": round(y[~m].mean() * 100, 1),
                "gap_pp": round((y[m].mean() - y[~m].mean()) * 100, 1),
                "flag_auc": round(roc_auc_score(y, m.astype(int)), 3),
                "new_share": round(new[m].mean() * 100, 1),
                "new_share_obs": round(new[~m].mean() * 100, 1),
                "high_band": round(seg[m].ge(5).mean() * 100, 1),
                "high_band_obs": round(seg[~m].ge(5).mean() * 100, 1),
                "smd_purchase": round(smd(purchase, m), 2),
                "spend_if_visit": round(spend[(y == 1) & m].mean(), 1),
                "spend_if_visit_obs": round(spend[(y == 1) & ~m].mean(), 1),
            }
        )
    prof = pd.DataFrame(rows).set_index("column")
    print("\n--- Missingness profile (missing vs observed) ---")
    print(prof.to_string())
    return prof


def inspect_data(raw_train, raw_deploy):
    # Text-level first impression: must run before the numeric cast,
    # otherwise '3) 200 - 350' and '1,000 +' are converted away
    overview(raw_train, "campaign_data")
    overview(raw_deploy, "next_campaign")

    for df in (raw_train, raw_deploy):
        for c in cfg.NUM_COLS:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    raw_train["visit"] = raw_train["visit"].astype(int)

    numeric_summary(raw_train, cfg.NUM_COLS + ["visit"])

    print(f"\ntrain {raw_train.shape}  deploy {raw_deploy.shape}")
    print("columns present in train only:",
          sorted(set(raw_train) - set(raw_deploy)))

    print("\n--- purchase_segment consistency ---")
    for nm, d in (("campaign_data", raw_train), ("next_campaign", raw_deploy)):
        cons = segment_consistency(d)
        print(
            f"  {nm:14s} checked {cons['checked']
                :,} | mismatch {cons['mismatch']} "
            f"| label missing {cons['label_missing']}"
        )

    print("\n--- Category levels ---")
    print(
        raw_train[["zip_area", "channel",
                   "email_segment", "delivery", "marriage"]]
        .apply(lambda s: sorted(s.dropna().unique()))
        .to_string()
    )

    print("\n--- Duplicates and ID integrity ---")
    print("duplicate Customer_ID:", int(
        raw_train["Customer_ID"].duplicated().sum()))
    print(
        "ID overlap between files:",
        len(set(raw_train["Customer_ID"]) & set(raw_deploy["Customer_ID"])),
    )

    missing_profile(raw_train)

    print("\n--- Treatment arms and class imbalance ---")
    print(raw_train["email_segment"].value_counts().to_string())
    print(
        f"positive rate {raw_train['visit'].mean() * 100:.2f}%  "
        f"imbalance 1:{1 / raw_train['visit'].mean() - 1:.1f}  "
        f"break-even lift {cfg.BREAKEVEN_PP:.1f}pp"
    )

    # Missing rates should be equal across arms; inequality means missingness
    # is related to the email received (confounding between arm and data quality)
    print("\nMissing rate by arm (should be equal):")
    for c in ["zip_area", "channel", "recency", "age", "satisfaction_score"]:
        rates = [
            round(
                float(
                    raw_train.loc[raw_train["email_segment"]
                                  == a, c].isna().mean()
                    * 100
                ),
                2,
            )
            for a in ["No E-Mail", "Mens E-Mail", "Womens E-Mail"]
        ]
        print(f"  {c:20} {rates}")
