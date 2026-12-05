import config as cfg
from pathlib import Path
import json
import numpy.typing as npt
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from models.common import predict


def get_model_paths(results_dir: Path) -> list[tuple[Path, Path]]:
    model_dirs = [p.parent for p in results_dir.rglob(
        "model.pkl") if p.is_file()]
    models = []
    for dir in model_dirs:
        models.append((dir / "model.pkl", dir / "info.json"))
    return models


def evaluate_models(X: npt.NDArray, y: npt.NDArray):
    max_f1 = 0
    max_info = None
    for model_path, info_path in get_model_paths(cfg.RESULTS_DIR):
        info_file = open(info_path, 'r')
        info = json.load(info_file)
        info_file.close()
        print(f"\n\nModel:{info["model"]}; Params: {
              info["params"]}; Data: {info["sampling_method"]}")

        y_pred = predict(X, model_path)
        # Results scores
        results = {}
        results["accuracy"] = accuracy_score(y, y_pred > 0.5)
        results["f1"] = f1_score(y, y_pred > 0.5)
        results["precision"] = precision_score(y, y_pred > 0.5)
        results["recall"] = recall_score(y, y_pred > 0.5)
        results["roc_auc_score"] = roc_auc_score(y, y_pred)
        info["results"] = results
        for key, value in results.items():
            print(f"{key}: {value}")
        info_path.write_text(
            json.dumps(
                info,
                sort_keys=True,
                indent=4
            )
        )
        if results["f1"] > max_f1:
            max_f1 = results["f1"]
            max_info = info
    print(f"MAX {max_info}")
