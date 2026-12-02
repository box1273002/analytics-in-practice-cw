from collections.abc import Callable
import numpy.typing as npt
from sklearn.model_selection import train_test_split
from models.tree_models import train_random_forest, train_decision_tree, train_xgboost
from models.prob_models import train_naive_bayes
from models.linear_models import train_svm
from itertools import product
import hashlib
import json
from pathlib import Path
import os

TrainingFunction = Callable[[npt.NDArray, npt.NDArray, npt.NDArray], npt.NDArray]

EVAL_MODELS = {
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
    "xg_boost": (
        train_xgboost,
        {
            "n_estimators": list(range(100, 251, 25)),
            "learning_rate": [0.001, 0.01, 0.05, 0.1],
        },
    ),
    "naive_bayes": (train_naive_bayes,{}),
    "svm": (
        train_svm,
        [{
            "kernel": [ "rbf", "linear", "sigmoid"],
            "class_weight": ["balanced"]
        },
        {
            "kernel": ["poly"],
            "degree": [2,3,4,5],
            "class_weight": ["balanced"]
        }]
    )
    
}

RESULTS_DIR = Path(__file__).parent.parent / "results"


def get_dump_path(model, hash_id: str):
    return RESULTS_DIR / model / f"{hash_id}.json"


def get_run_hash(identity: dict) -> tuple[str, bool]:
    hash_id = hashlib.sha256(
        json.dumps(identity, sort_keys=True, default=str).encode()
    ).hexdigest()[:12]
    exists = os.path.isfile(get_dump_path(identity["model"], hash_id))
    return hash_id, exists


def dump_result(hash_id: str, result: dict):
    dump_path = get_dump_path(result["model"], hash_id)
    dump_path.parent.mkdir(parents=True, exist_ok=True)
    dump_path.write_text(json.dumps(result, sort_keys=True, indent=4))


def get_expanded(eval_options: dict[str,tuple[TrainingFunction, dict | list]]):
    expanded = []
    for name, config in eval_options.items():
        train, opts_list = config
        if not isinstance(opts_list,list):
            opts_list = [opts_list]
        for opts in opts_list:
            keys = opts.keys()
            for values in product(*opts.values()):
                expanded.append(
                     (name, train, dict(zip(keys, values)))
                )
    return expanded


def evaluate_models(X: npt.NDArray, y: npt.NDArray):
    # Splitting between training and (test + eval)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    X_test, X_eval, y_test, y_eval = train_test_split(
        X_test, y_test, test_size=0.5, random_state=42, stratify=y_test
    )
    for name, train, params in get_expanded(EVAL_MODELS):
        identity = {
            "model": name,
            "params": params,
        }
        hash, exists = get_run_hash(identity)
        if exists:
            print(f"Skipping {name}, Params: {params}")
            continue
        print(f"Training {name}, Params: {params}")
        result = {
            **identity,
            "predictions": train(X_train, y_train, X_test, params).tolist(),
        }
        dump_result(hash, result)
