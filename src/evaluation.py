from pathlib import Path
import numpy.typing as npt
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from models.common import ModelWrapper


def get_model_paths(results_dir: Path) -> list[tuple[Path, Path]]:
    model_dirs = [p.parent for p in results_dir.rglob(
        "model.pkl") if p.is_file()]
    models = []
    for dir in model_dirs:
        models.append((dir / "model.pkl", dir / "info.json"))
    return models


def evaluate_model(
        X_test: npt.NDArray,
        y_test: npt.NDArray,
        model: ModelWrapper,
) -> dict:
    y_pred = model.predict_data(X_test)
    results = {}
    results["accuracy"] = accuracy_score(y_test, y_pred > 0.5)
    results["f1"] = f1_score(y_test, y_pred > 0.5)
    results["precision"] = precision_score(y_test, y_pred > 0.5)
    results["recall"] = recall_score(y_test, y_pred > 0.5)
    results["roc_auc_score"] = roc_auc_score(y_test, y_pred)
    return results
