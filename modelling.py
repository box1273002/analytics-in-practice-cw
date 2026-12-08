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
from sklearn.naive_bayes import BernoulliNB
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
import torch
import torch.nn as nn
import optuna
from sklearn.metrics import (
    accuracy_score,
    auc,
    f1_score,
    average_precision_score,
    precision_recall_curve,
    recall_score,
    roc_auc_score,
    roc_curve
)
import matplotlib.pyplot as plt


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
) -> tuple[npt.NDArray, list[str]]:
    df = df.copy()
    df = exclude_features(df, excluded_features)
    df = onehot_encode_categories(df, cat_info)
    print("\n--- Extracted Features ---")
    print("\n".join(df.columns))
    return np.asarray(df), list(df.columns)


def extract_labels(df: pd.DataFrame) -> npt.NDArray:
    return np.asarray(df["visit"])


# ----------------------------------------------------------------
# 4. Splitting and balancing
# ----------------------------------------------------------------

# Unfortunely because train_test_split + sampler can work with
# both df and ndarray type casting is need to keep the type checker
# happy.
SamplingOpts = Literal["oversampling", "undersampling", None]


def split_data(
        X: npt.NDArray,
        y: npt.NDArray,
) -> tuple[
    npt.NDArray,
    npt.NDArray,
    npt.NDArray,
    npt.NDArray,
    npt.NDArray,
    npt.NDArray
]:
    # Splitting between training and (test + eval)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    X_test, X_eval, y_test, y_eval = train_test_split(
        X_test, y_test, test_size=0.5, random_state=42, stratify=y_test
    )
    return (
        cast(npt.NDArray, X_train),
        cast(npt.NDArray, X_test),
        cast(npt.NDArray, X_eval),
        cast(npt.NDArray, y_train),
        cast(npt.NDArray, y_test),
        cast(npt.NDArray, y_eval),
    )


def balance_data(
        X: npt.NDArray,
        y: npt.NDArray,
        method: Literal["oversampling", "undersampling"] | None = None
) -> tuple[npt.NDArray, npt.NDArray]:

    match method:
        case "oversampling":
            sampler = RandomOverSampler(random_state=42)
            return cast(
                tuple[npt.NDArray, npt.NDArray],
                sampler.fit_resample(X, y)
            )
        case "undersampling":
            sampler = RandomUnderSampler(random_state=42)
            return cast(
                tuple[npt.NDArray, npt.NDArray],
                sampler.fit_resample(X, y)
            )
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
        return self.network(x)

    def predict(self, x: npt.NDArray) -> npt.NDArray:
        x_imputed = np.array(self.pipeline.transform(x)).astype(np.float32)
        x_tensor = torch.from_numpy(x_imputed)
        return torch.sigmoid(self.forward(x_tensor)).detach().cpu().numpy()


def train_nn(
    train_x: npt.NDArray,
    train_y: npt.NDArray,
    params: dict
) -> ModelWrapper:
    np.random.seed(42)
    torch.manual_seed(42)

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
# 6. Model Training
# ----------------------------------------------------------------

class TrainingOptions:
    def __init__(
        self,
        params: dict,
        balancer: SamplingOpts
    ) -> None:
        self.params = params
        self.balancer: SamplingOpts = balancer


def train_model(
    X_train: npt.NDArray,
    y_train: npt.NDArray,
    train_func: TrainingFunction,
    opts: TrainingOptions
) -> ModelWrapper:
    X_balanced, y_balanced = balance_data(
        X_train,
        y_train,
        opts.balancer
    )
    model = train_func(
        X_balanced,
        y_balanced,
        opts.params
    )
    return model


# ----------------------------------------------------------------
# 7. Hyperparameter Tuning
# ----------------------------------------------------------------

def finetune_hyperparams(
    X_train: npt.NDArray,
    X_test: npt.NDArray,
    y_train: npt.NDArray,
    y_test: npt.NDArray,
    train_func: TrainingFunction,
    params: dict,
    sampling_opts: list[SamplingOpts],
    n_trials: int
) -> tuple[ModelWrapper, float, dict]:
    best = {
        "model": None,
        "score": 0,
    }

    def objective(trial: optuna.Trial, best: dict) -> float:
        # Get options
        run_params = {}
        for param, dist in params.items():
            if callable(dist):
                run_params[param] = dist(trial)
            else:
                run_params[param] = dist
        balancer = trial.suggest_categorical(
            "data_balancer", sampling_opts
        )

        # Train model
        opts = TrainingOptions(
            run_params,
            cast(SamplingOpts, balancer)
        )
        model = train_model(
            X_train,
            y_train,
            train_func,
            opts
        )

        # Test model
        y_pred = model.predict_data(X_test)
        score = average_precision_score(y_test, y_pred)
        if score > best["score"]:
            best["model"] = model
            best["score"] = score
        return score

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42)
    )
    study.optimize(lambda trial: objective(trial, best), n_trials)
    print(f"Best parameters: {study.best_params}")
    print(f"Best score: {study.best_value}")
    return cast(ModelWrapper, best["model"]), cast(float, best["score"]), study.best_params

# ----------------------------------------------------------------
# X. Plotting data
# ----------------------------------------------------------------


def plot_roc_curve(
        models: dict[str, ModelWrapper],
        X: npt.NDArray,
        y: npt.NDArray,
        output_dir: Path
) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))

    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curve')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])

    ax.plot([0, 1], [0, 1], 'k--', label='Baseline')

    for name, model in models.items():
        y_score = model.predict_data(X)

        fpr, tpr, thresholds = roc_curve(y, y_score)
        roc_auc = auc(fpr, tpr)

        ax.plot(
            fpr,
            tpr,
            label=f'{name} (AUC = {roc_auc:.3f})'
        )

    ax.legend(loc='lower right')
    fig.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / 'roc_curve.png', dpi=300, bbox_inches='tight')

    plt.close(fig)


def plot_pr_curve(
        models: dict[str, ModelWrapper],
        X: npt.NDArray,
        y: npt.NDArray,
        output_dir: Path
) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))

    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title('Precision-Recall Curve')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])

    baseline = np.mean(y)
    ax.axhline(
        y=baseline,
        color='gray',
        linestyle='--',
        label=f'Random baseline ({baseline:.3f})'
    )

    for name, model in models.items():
        y_score = model.predict_data(X)

        precision, recall, thresholds = precision_recall_curve(y, y_score)
        avg_precision = average_precision_score(y, y_score)

        ax.plot(
            recall,
            precision,
            label=f'{name} (AP = {avg_precision:.3f})'
        )

    ax.legend(loc='lower left')
    fig.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / 'pr_curve.png', dpi=300, bbox_inches='tight')

    plt.close(fig)

# ----------------------------------------------------------------
# X. Select outcomes
# ----------------------------------------------------------------


def recommend_actions(
    model: ModelWrapper,
    X_deploy: npt.NDArray,
    feats: list[str],
    email_cost: float,
    spend_per_visit: float
):

    email_indices = [i for i, feat in enumerate(
        feats) if "email_segment" in feat]

    expected_vals = []
    actions = np.array(["No E-Mail", "Mens E-Mail", "Womens E-Mail"])
    for action in actions:
        cost = 0 if "No Email" else email_cost
        copy = X_deploy.copy()
        # Reset so all email indices are zero (Mens email false womens false)
        copy[:, email_indices] = 0

        # Set the action to true
        action_indexs = [i for i, feat in enumerate(
            feats) if action in feat]
        copy[:, action_indexs] = 1

        # get expected value
        probs = model.predict_data(copy)
        expected_vals.append(probs * spend_per_visit - cost)
    stack = np.stack(expected_vals, axis=1)

    return list(actions[np.argmax(stack, axis=1)]), np.max(stack, axis=1)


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
SAMPLING_OPTS: list[SamplingOpts] = ["oversampling", "undersampling"]

# 7. Model Finetuning
EVAL_MODELS: dict[str, tuple[TrainingFunction, dict]] = {
    # "svm": (
    #     train_svm,
    #     {
    #         "kernel": lambda trial: trial.suggest_categorical("kernel", ["rbf", "linear", "sigmoid"]),
    #         "degree": lambda trial: trial.suggest_int("degree", 2, 5),
    #         "C": lambda trial: trial.suggest_float("C", 0, 1)
    #
    #     }
    # ),
    "nn": (
        train_nn,
        {
            "width": lambda trial: trial.suggest_int("width", 32, 128),
            "n_layers": lambda trial: trial.suggest_int("n_layers", 2, 6),
            "lr": lambda trial: trial.suggest_float("lr", 0.0001, 0.1, log=True),
            "epochs": lambda trial: trial.suggest_int("epochs", 50, 150),
            "batch_size": lambda trial: trial.suggest_int("batch_size", 32, 256),
            "l2_lambda": lambda trial: trial.suggest_float("l2_lambda", 0.00001, 0.01, log=True)
        }
    ),
    "naive_bayes": (train_naive_bayes, {}),
    "decision_tree": (
        train_decision_tree,
        {
            "min_samples_split": lambda trial: trial.suggest_int("min_samples_split", 2, 25),
            "max_depth": lambda trial: trial.suggest_int("max_depth", 2, 25),
        },
    ),
    "random_forest": (
        train_random_forest,
        {
            "n_estimators": lambda trial: trial.suggest_int("n_estimators", 50, 300),
            "min_samples_split": lambda trial: trial.suggest_int("min_samples_split", 2, 25),
            "max_depth": lambda trial: trial.suggest_int("max_depth", 2, 25),
        },
    ),
    "xg_boost": (
        train_xgboost,
        {
            "n_estimators": lambda trial: trial.suggest_int("n_estimators", 50, 300),
            "learning_rate": lambda trial: trial.suggest_float("learning_rate", 0.0001, 0.1, log=True),
        },
    ),
}
NUM_TRIALS = 50

OUTPUT_DIR = Path(__file__).parent / "output"

COST_PER_EMAIL = 3.50  # cost per email sent
# average customer spend per visit
SPEND_PER_VISIT = 93.0


# ----------------------------------------------------------------
# X. Pipeline
# ----------------------------------------------------------------


def main(hyperparameters: dict[str, dict] = {}):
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
    train_features, _ = extract_features(
        train_clean, EXCLUDED_FEATURES, CAT_INFO)
    train_labels = extract_labels(train_clean)

    deploy_features, feats = extract_features(
        deploy_clean, EXCLUDED_FEATURES, CAT_INFO)

    # 4. Split Data
    X_train, X_test, X_eval, y_train, y_test, y_eval = split_data(
        train_features, train_labels)

    models: dict[str, ModelWrapper] = {}
    model_scores: dict[str, float] = {}
    # 5/6. Training hyperparameters finetuning
    for name, (train_func, params) in EVAL_MODELS.items():
        if name in hyperparameters.keys():
            opts = TrainingOptions(
                balancer=params.pop("data_balancer"),
                params=params
            )
            models[name] = train_model(
                X_train,
                y_train,
                train_func,
                opts
            )
        else:
            result = finetune_hyperparams(
                X_train,
                X_test,
                y_train,
                y_test,
                train_func,
                params,
                SAMPLING_OPTS,
                NUM_TRIALS
            )
            models[name], model_scores[name], hyperparameters[name] = result

    # Extracting the best model before using the eval data
    best_name = max(model_scores, key=lambda key: model_scores[key])
    print(f"Best Model: {best_name}; Params: {
          hyperparameters[best_name]}; Score: {model_scores[best_name]}"
          )
    best_model = models[best_name]

    # Plot model performance
    plot_roc_curve(
        models,
        X_eval,
        y_eval,
        OUTPUT_DIR
    )
    plot_pr_curve(
        models,
        X_eval,
        y_eval,
        OUTPUT_DIR
    )
    # Still needs to be reworked
    recommendations, ev = recommend_actions(
        best_model,
        deploy_features,
        feats,
        COST_PER_EMAIL,
        SPEND_PER_VISIT
    )
    recommendation = pd.DataFrame({
        "Customer_ID": deploy_clean.pop("Customer_ID"),
        "EV": ev,
        "Action": recommendations,
    })
    recommendation.to_csv(OUTPUT_DIR / "recommendation.csv")


if __name__ == "__main__":
    main()
