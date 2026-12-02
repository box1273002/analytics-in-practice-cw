import numpy.typing as npt

from itertools import product
import hashlib
import json
from models.common import TrainingFunction
import os
import config as cfg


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


def get_expanded(
        eval_options: dict[str, tuple[TrainingFunction, dict | list]]
) -> list[tuple[str, TrainingFunction, dict]]:
    expanded: list[tuple[str, TrainingFunction, dict]] = []
    for name, config in eval_options.items():
        train, opts_list = config
        if not isinstance(opts_list, list):
            opts_list = [opts_list]
        for opts in opts_list:
            keys = opts.keys()
            for values in product(*opts.values()):
                expanded.append(
                    (name, train, dict(zip(keys, values)))
                )
    return expanded


def train_models(
    X_train: npt.NDArray,
    X_test: npt.NDArray,
    y_train: npt.NDArray,
    data_identity: dict
) -> None:
    for name, train, params in get_expanded(cfg.EVAL_MODELS):
        identity = {
            "model": name,
            "params": params,
            **data_identity
        }
        hash, exists = get_run_hash(identity)
        if exists:
            print(f"Skipping {name}, Params: {params}")
            continue
        print(f"Training {name}, Params: {params}, Data: {data_identity}")
        result = {
            **identity,
            "predictions": (
                train(X_train, y_train, params)
                .predict_data(X_test)
                .tolist()
            ),
        }
        dump_result(hash, result)
