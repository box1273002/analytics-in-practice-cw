import joblib
import os
import json
import hashlib
from pathlib import Path
import pandas as pd
import numpy as np
import numpy.typing as npt
from sklearn.model_selection import train_test_split
from typing import Literal, cast
from imblearn.over_sampling import RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from collections.abc import Callable
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.naive_bayes import BernoulliNB
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import optuna
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    average_precision_score
)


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
    seg_bins: list[float],
    logs: list[LogEntry],
) -> pd.DataFrame:
    """
    Redundancy: purchase_segment is a coarse copy of purchase, and its label is
    missing for some rows while the amount is always present.
    Keep the continuous purchase; rebuild an ordinal for reporting only
    """
    df = df.copy()
    df["purchase_segment_ord"] = parse_segment(df, seg_bins)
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
    seg_bins: list[float],
    cat_mappings: dict[str, dict[int, str]],
    cat_cols: list[str],
) -> tuple[pd.DataFrame, list[LogEntry]]:
    """Apply the cleaning decisions.

    No value is invented for a missing cell, except an explicit 'Unknown'
    level for the two nominal variables where the blank is a real signal.
    """
    logs = []
    df = df.copy()

    df = handle_missing_data(df, logs)
    df = handle_purchase_segment(df, seg_bins, logs)
    df = handle_numeric_categories(df, cat_mappings, logs)

    # Nominal categories declared explicitly
    for c in cat_cols:
        df[c] = df[c].astype("category")

    return df, logs


# ----------------------------------------------------------------
# 3. Feature Extraction
# ----------------------------------------------------------------

def onehot_encode_categories(df: pd.DataFrame, cat_info: list[dict]):
    df = df.copy()
    for col_info in cat_info:
        if not col_info["name"] in df.columns:
            continue
        dummies = pd.get_dummies(
            df[col_info["name"]],
            prefix=col_info["name"],
            dtype=int
        )
        if "dummy" in col_info.keys():
            dummies = dummies.drop(
                columns=f"{col_info["name"]}_{col_info["dummy"]}"
            )
        if "comb" in col_info.keys():
            mask = dummies.pop(
                f"{col_info["name"]}_{col_info["comb"]}"
            )
            dummies.loc[mask, :] = 1
        df = df.drop(columns=col_info["name"])
        df = pd.concat([df, dummies], axis=1)
    return df


def exclude_features(
        df: pd.DataFrame,
        features: list[str]
) -> pd.DataFrame:
    df = df.copy()
    # Ignore failure to drop possibly visit column
    df = df.drop(columns=features, errors="ignore")
    print("\n--- Dropped Features ---")
    print("\n".join(features))
    return df


def extract_features(
    df: pd.DataFrame,
    excluded_features: list[str],
    cat_info: list[dict]
) -> npt.NDArray:
    df = df.copy()
    df = exclude_features(df, excluded_features)
    df = onehot_encode_categories(df, cat_info)
    print("\n--- Extracted Features ---")
    print("\n".join(df.columns))
    return np.asarray(df)


def extract_labels(df: pd.DataFrame) -> npt.NDArray:
    return np.asarray(df["visit"])


# ----------------------------------------------------------------
# 4. Splitting and balancing
# ----------------------------------------------------------------

# Unfortunely because train_test_split + sampler can work with
# both df and ndarray type casting is need to keep the type checker
# happy.
DataPairs = tuple[npt.NDArray, npt.NDArray]


def split_data(
        X: npt.NDArray,
        y: npt.NDArray,
) -> tuple[DataPairs, DataPairs, DataPairs]:
    # Splitting between training and (test + eval)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    X_test, X_eval, y_test, y_eval = train_test_split(
        X_test, y_test, test_size=0.5, random_state=42, stratify=y_test
    )
    return (
        cast(DataPairs, (X_train, y_train)),
        cast(DataPairs, (X_test, y_test)),
        cast(DataPairs, (X_eval, y_eval))
    )


def balance_data(
        X: npt.NDArray,
        y: npt.NDArray,
        method: Literal["oversampling", "undersampling"] | None = None
) -> DataPairs:

    match method:
        case "oversampling":
            sampler = RandomOverSampler(random_state=42)
            return cast(DataPairs, sampler.fit_resample(X, y))
        case "undersampling":
            sampler = RandomUnderSampler(random_state=42)
            return cast(DataPairs, sampler.fit_resample(X, y))
        case _:
            return X, y

# ----------------------------------------------------------------
# 5. Model Definitions
# ----------------------------------------------------------------

# 5.0 COMMON WRAPPER

# This common wrapper creates a common interface for all the upcoming
# Models allow the rest of the code to be mostly framework (e.g. sklearn
# vs pytorch) agnostic.


class ModelWrapper[T]:
    def __init__(self, model: T, predict_method: str):
        if not callable(getattr(model, predict_method, None)):
            raise ValueError(
                f"Provided method '{
                    predict_method}' is not implement in provided model."
            )
        self.model = model
        self.predict_method = predict_method

    def predict_data(self, X: npt.NDArray) -> npt.NDArray:
        """
        Calls prediction function of the wrapper. If its predict_proba
        and produces a (n,2) array it returns P(Y=1).
        """
        predictions = getattr(self.model, self.predict_method)(X)
        if self.predict_method == "predict_proba":
            predictions = predictions[:, 1]
        return predictions


TrainingFunction = Callable[[npt.NDArray,
                             npt.NDArray, dict], ModelWrapper]

# 5.1 TREE MODELS


def train_decision_tree(
    train_x: npt.NDArray,
    train_y: npt.NDArray,
    params: dict
) -> ModelWrapper:
    """ """
    model = DecisionTreeClassifier(random_state=42, **params)
    model = model.fit(train_x, train_y)
    return ModelWrapper(
        model,
        "predict_proba"
    )


def train_random_forest(
    train_x: npt.NDArray,
    train_y: npt.NDArray,
    params: dict
) -> ModelWrapper:
    model = RandomForestClassifier(random_state=42, **params)
    model = model.fit(train_x, train_y)
    return ModelWrapper(
        model,
        "predict_proba"
    )


def train_xgboost(
    train_x: npt.NDArray,
    train_y: npt.NDArray,
    params: dict
) -> ModelWrapper:
    model = XGBClassifier(**params)
    model.fit(train_x, train_y)
    return ModelWrapper(
        model,
        "predict_proba"
    )

# 5.3 BAYESIAN MODELS


def train_naive_bayes(
    train_x: npt.NDArray,
    train_y: npt.NDArray,
    params: dict
) -> ModelWrapper:
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", BernoulliNB(**params))
    ])
    pipeline.fit(train_x, train_y)

    return ModelWrapper(
        pipeline,
        "predict_proba"
    )

# 5.4 LINEAR MODELS


def train_svm(
    train_x: npt.NDArray,
    train_y: npt.NDArray,
    params: dict
) -> ModelWrapper:
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", SVC(**params, random_state=42))
    ])
    pipeline = pipeline.fit(train_x, train_y)
    return ModelWrapper(pipeline, "predict")


# 5.5 NEURAL NETWORK MODELS


class FeedForwardNN(nn.Module):
    def __init__(
        self,
        n_input: int,
        n_layers: int,
        width: int,
        pipeline: Pipeline
    ):
        super().__init__()
        layers: list[nn.Module] = [
            nn.Linear(n_input, width),
        ]
        for _ in range(n_layers):
            layers.append(nn.ReLU())
            layers.append(nn.Linear(width, width))
        layers.append(nn.Linear(width, 1))

        self.network = nn.Sequential(*layers)
        self.pipeline = pipeline

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)

    def predict(self, x: npt.NDArray) -> npt.NDArray:
        x_imputed = np.array(self.pipeline.transform(x)).astype(np.float32)
        x_tensor = torch.from_numpy(x_imputed)
        return torch.sigmoid(self.network(x_tensor)).detach().cpu().numpy()


def train_nn(
    train_x: npt.NDArray,
    train_y: npt.NDArray,
    params: dict
) -> ModelWrapper:

    # Transforming
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    train_x = pipeline.fit_transform(train_x).astype(np.float32)
    train_y = train_y.astype(np.float32)

    n_input = train_x.shape[1]
    width = params["width"]
    n_layers = params["n_layers"]
    lr = params["lr"]
    epochs = params["epochs"]
    batch_size = params["batch_size"]
    l2_lambda = params["l2_lambda"]

    # To tensors and onto device
    X_tensor = torch.from_numpy(train_x)
    y_tensor = torch.from_numpy(train_y).reshape(-1, 1)

    model = FeedForwardNN(n_input, n_layers, width, pipeline)
    model.network
    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr,
        weight_decay=l2_lambda
    )

    for epoch in range(epochs):
        epoch_loss = 0
        num_batches = 0
        indices = torch.randperm(X_tensor.size(0))
        for start in range(0, X_tensor.size(0), batch_size):
            batch_indices = indices[start:start + batch_size]
            X_batch, y_batch = X_tensor[batch_indices], y_tensor[batch_indices]

            # Forward pass
            predictions = model.forward(X_batch)

            # Calculate loss
            loss = criterion(predictions, y_batch)

            # Backpropagation
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            num_batches += 1

        if epoch % 10 == 0:
            print(f"Epoch [{epoch+1}/{epochs}]")
            print(f"Epoch Loss: {epoch_loss / num_batches:.4f}")
    return ModelWrapper(model, "predict")


# ----------------------------------------------------------------
# 6. Model Training / STORAGE
# ----------------------------------------------------------------


# 6.1 MODEL STORING / LOADING


def get_run_hash(identity: dict) -> str:
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True, default=str).encode()
    ).hexdigest()[:12]


def get_dump_path(identity: dict, results_dir: Path) -> tuple[Path, Path]:
    dir = results_dir / identity["model"] / get_run_hash(identity)
    return dir / "model.pkl", dir / "info.json"


def model_exists(identity: dict, results_dir: Path) -> bool:
    model_path, info_path = get_dump_path(identity, results_dir)
    return os.path.isfile(model_path) and os.path.isfile(info_path)


def load_model(identity: dict, results_dir: Path) -> ModelWrapper:
    model_path, _ = get_dump_path(identity, results_dir)
    return joblib.load(model_path)


def dump_model(model: ModelWrapper, identity: dict, results_dir: Path):
    model_path, info_path = get_dump_path(identity, results_dir)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    info_path.write_text(
        json.dumps(
            identity,
            sort_keys=True,
            indent=4
        )
    )

# 6.2 TRAINING / RETRIEVAL


def train_model(
    X_train: npt.NDArray,
    y_train: npt.NDArray,
    identity: dict,
    train_func: TrainingFunction,
    results_dir: Path
) -> ModelWrapper:
    info_string = f"Model: {identity["model"]}, Params: {
        identity["params"]}, Data: {identity["data_balancer"]}"
    exists = model_exists(identity, results_dir)
    if exists:
        print(f"Loading - {info_string}")
        model = load_model(identity, results_dir)
    else:
        print(f"Training - {info_string}")
        model = train_func(X_train, y_train, identity["params"])
        dump_model(model, identity, results_dir)
    return model

# ----------------------------------------------------------------
# 7. Hyperparameter Tuning
# ----------------------------------------------------------------


def get_trial_identity(trial: optuna.Trial, opts: dict) -> dict:
    run_params = {}
    for param, dist in opts["params"].items():
        if callable(dist):
            run_params[param] = dist(trial)
        else:
            run_params[param] = dist
    return {
        "model": opts["model"],
        "data_balancer": opts["data_balancer"](trial),
        "params": run_params

    }


def finetune_hyperparams(
    X_train,
    X_test,
    y_train,
    y_test,
    train_func: TrainingFunction,
    opts: dict,
    eval_metric: Literal["accuracy", "f1", "average_precision"],
    n_trials: int
) -> dict:
    def objective(trial: optuna.Trial) -> float:
        # Get options
        trial_identity = get_trial_identity(trial, opts)

        # Run training

        X_balanced, y_balanced = balance_data(
            X_train,
            y_train,
            trial_identity["data_balancer"]
        )
        model = train_model(
            X_balanced,
            y_balanced,
            trial_identity,
            train_func, Path.cwd() / "results"
        )
        y_pred = model.predict_data(X_test)
        print(y_pred)
        match eval_metric:
            case "accuracy":
                return accuracy_score(y_test, y_pred > 0.5)
            case "f1":
                return f1_score(y_test, y_pred > 0.5)
            case "average_precision":
                return average_precision_score(y_test, y_pred)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials)
    print(f"Best parameters: {study.best_params}")
    print(f"Best score: {study.best_value}")
    return study.best_params


# ----------------------------------------------------------------
# X. Config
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
        "dummy": "Unknown",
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

EXCLUDED_FEATURES = [
    # Identifier
    "Customer_ID",
    # Zero Variance
    "account",
    # Coarse
    "purchase_segment_ord",
    # Target
    "spend",
    "visit"
]

# 4. SPLITING AND SAMPLING
SAMPLING_OPTS = ["oversampling", "undersampling", None]

# 6. Data loading
RESULTS_DIR = Path(__file__) / "results"

# 7. Model Finetuning
EVAL_MODELS = {
    # "nn": (
    #     train_nn,
    #     {
    #         "width": lambda trial: trial.suggest_int("width", 32, 128),
    #         "n_layers": lambda trial: trial.suggest_int("n_layers", 2, 6),
    #         "lr": lambda trial: trial.suggest_float("lr", 0.0001, 0.1, log=True),
    #         "epochs": lambda trial: trial.suggest_int("epochs", 50, 150),
    #         "batch_size": lambda trial: trial.suggest_int("batch_size", 32, 256),
    #         "l2_lambda": lambda trial: trial.suggest_float("l2_lambda", 0.00001, 0.01, log=True)
    #     }
    # ),
    # "naive_bayes": (train_naive_bayes, {}),
    "decision_tree": (
        train_decision_tree,
        {
            "min_samples_split": lambda trial: trial.suggest_int("min_sample_split", 2, 25),
            "max_depth": lambda trial: trial.suggest_int("max_depth", 2, 25),
        },
    ),
    "random_forest": (
        train_random_forest,
        {
            "n_estimators": lambda trial: trial.suggest_int("n_estimators", 50, 300),
            "min_samples_split": lambda trial: trial.suggest_int("min_sample_split", 2, 25),
            "max_depth": lambda trial: trial.suggest_int("max_depth", 2, 25),
        },
    ),
    "xg_boost": (
        train_xgboost,
        {
            "n_estimators": lambda trial: trial.suggest_int("n_estimators", 50, 300),
            "min_samples_split": lambda trial: trial.suggest_int("min_sample_split", 2, 25),
            "max_depth": lambda trial: trial.suggest_int("max_depth", 2, 25),
            "learning_rate": lambda trial: trial.suggest_float("learning_rate", 0.0001, 0.1, log=True)
        },
    ),
}


# ----------------------------------------------------------------
# X. Pipeline
# ----------------------------------------------------------------


def main():
    # 1. Load data
    raw_train = load_data(TRAIN_FILE)
    raw_deploy = load_data(DEPLOY_FILE)

    # 2. Clean data
    train_clean, logs = clean(raw_train, SEG_BINS, CATEGORY_MAPPINGS, CAT_COLS)
    deploy_clean, _ = clean(raw_deploy,  SEG_BINS, CATEGORY_MAPPINGS, CAT_COLS)
    print("\n--- Cleaning log ---")
    for step, col, why in logs:
        print(f"  {step:18} {col:20} {why}")

    # 3. Extract features
    train_features = extract_features(train_clean, EXCLUDED_FEATURES, CAT_INFO)
    train_labels = extract_labels(train_clean)

    deploy_features = extract_features(
        deploy_clean, EXCLUDED_FEATURES, CAT_INFO)

    # 4.Split Data
    train, test, eval = split_data(train_features, train_labels)
    X_train, y_train = train
    X_test, y_test = test
    for name, (train_func, params) in EVAL_MODELS.items():
        opts = {
            "model": name,
            "params": params,
            "data_balancer": lambda trial: trial.suggest_categorical(
                "data_sampling",
                SAMPLING_OPTS
            ),
        }
        finetune_hyperparams(
            X_train,
            X_test,
            y_train,
            y_test,
            train_func,
            opts,
            "f1",
            50
        )


if __name__ == "__main__":
    main()
