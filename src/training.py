import numpy.typing as npt

from itertools import product
import hashlib
import json
from models.common import ModelWrapper, TrainingFunction
import os
import joblib
import config as cfg
from pathlib import Path


def get_dump_path(model: str, hash_id: str) -> tuple[Path, Path]:
    dir = cfg.RESULTS_DIR / model / hash_id
    return dir / "model.pkl", dir / "info.json"


def get_run_hash(identity: dict) -> tuple[str, bool]:
    hash_id = hashlib.sha256(
        json.dumps(identity, sort_keys=True, default=str).encode()
    ).hexdigest()[:12]
    model_path, info_path = get_dump_path(identity["model"], hash_id)
    exists = os.path.isfile(model_path) and os.path.isfile(info_path)
    return hash_id, exists


def dump_model(hash_id: str, model: ModelWrapper, identity: dict):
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


def load_model(model: str, hash_id: str) -> ModelWrapper:
    model_path, _ = get_dump_path(model, hash_id)
    return joblib.load(model_path)


def train_model(
    X_train: npt.NDArray,
    y_train: npt.NDArray,
    identity: dict,
    train_func: TrainingFunction
) -> ModelWrapper:
    info_string = f"Model: {identity["model"]}, Params: {
        identity["params"]}, Data: {identity}"
    hash, exists = get_run_hash(identity)
    if exists:
        print(f"Loading - {info_string}")
        model = load_model(identity["model"], hash)
    else:
        print(f"Training - {info_string}")
        model = train_func(X_train, y_train, identity["params"])
        dump_model(hash, model, identity)
    return model
