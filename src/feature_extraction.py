import pandas as pd
import numpy as np
import config as cfg
import numpy.typing as npt


def onehot_encode_categories(df: pd.DataFrame):
    df = df.copy()
    for col_info in cfg.CAT_INFO:
        if not col_info["name"] in df.columns:
            continue
        dummies = pd.get_dummies(df[col_info["name"]], dtype=int)
        if "dummy" in col_info.keys():
            dummies = dummies.drop(columns=col_info["dummy"])
        if "comb" in col_info.keys():
            mask = dummies.pop(col_info["comb"])
            dummies.loc[mask, :] = 1
        df = df.drop(columns=col_info["name"])
        df = pd.concat([df, dummies], axis=1)
    return df


def exclude_features(
        df: pd.DataFrame,
        exclude_types: list[str] | None = None
) -> pd.DataFrame:
    df = df.copy()
    if exclude_types is None:
        exclude_types = list(cfg.EXCLUDEABLE_FEATURES.keys())
    excluded_cols = set()
    for exclude_type in exclude_types:
        cols = [col for col in cfg.EXCLUDEABLE_FEATURES[exclude_type]
                if col in df.columns]
        excluded_cols = excluded_cols.union(cols)
        df = df.drop(columns=cols)
    print("\n--- Dropped Features ---")
    print("\n".join(sorted(list(excluded_cols))))
    return df


def extract_features(
        df: pd.DataFrame,
        exclude_types: list[str] | None = None
) -> npt.NDArray:
    df = df.copy()
    df = exclude_features(df, exclude_types)
    df = onehot_encode_categories(df)
    print("\n--- Extracted Features ---")
    print("\n".join(df.columns))
    return np.asarray(df)


def extract_labels(df: pd.DataFrame) -> npt.NDArray:
    return np.asarray(df["visit"])
