import numpy.typing as npt

from itertools import product
import hashlib
import json
from models.common import ModelWrapper, TrainingFunction
import os
import joblib
import config as cfg


def get_dump_path(model, hash_id: str):
    dir = cfg.RESULTS_DIR / model / hash_id
    return dir / "model.pkl", dir / "info.json"


def get_run_hash(identity: dict) -> tuple[str, bool]:
    hash_id = hashlib.sha256(
        json.dumps(identity, sort_keys=True, default=str).encode()
    ).hexdigest()[:12]
    model_path, info_path = get_dump_path(identity["model"], hash_id)
    exists = os.path.isfile(model_path) and os.path.isfile(info_path)
    return hash_id, exists


def dump_result(hash_id: str, model: ModelWrapper, identity: dict):
    model_path, info_path = get_dump_path(identity["model"], hash_id)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    info_path.write_text(
        json.dumps(
            identity,
            sort_keys=True,
            indent=4
        )
    )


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
        dump_result(hash, train(X_train, y_train, params), identity)
