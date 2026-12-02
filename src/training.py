from collections.abc import Callable
import numpy.typing as npt
from sklearn.model_selection import train_test_split
from itertools import product
import hashlib
import json
from pathlib import Path
import os
import config as cfg

TrainingFunction = Callable[[npt.NDArray, npt.NDArray, npt.NDArray], npt.NDArray]




def get_dump_path(model, hash_id: str):
    return cfg.RESULTS_DIR / model / f"{hash_id}.json"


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


def train_models(X: npt.NDArray, y: npt.NDArray):
    # Splitting between training and (test + eval)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    X_test, X_eval, y_test, y_eval = train_test_split(
        X_test, y_test, test_size=0.5, random_state=42, stratify=y_test
    )
    for name, train, params in get_expanded(cfg.EVAL_MODELS):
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
