from typing import Any, Literal, Union

from narwhals.dtypes import Unknown

from evaluation import evaluate_model
from models.tree_models import (
    train_random_forest,
    train_decision_tree,
    train_xgboost,
)
from models.prob_models import train_naive_bayes
from models.linear_models import train_svm
from models.nn_models import train_nn
from models.common import TrainingFunction
from collections.abc import Callable
import optuna


# EVAL_MODELS: dict[
#     str,
#     tuple[TrainingFunction, dict[str, Callable[[optuna.Trial], object]]]
# ] = {
#     "nn": (
#         train_nn,
#         {
#             "width": [32, 64, 128],
#             "n_layers": [2, 3, 4],
#             "lr": [0.0001, 0.001, 0.005],
#             "epochs": [50, 100],
#             "batch_size": [32, 64, 128],
#             "l2_lambda": [0.00001, 0.0001, 0.001]
#
#         }
#     ),
#     "random_forest": (
#         train_random_forest,
#         {
#             "n_estimators": list(range(100, 251, 25)),
#             "min_samples_split": [2, 5, 10, 15, 20],
#         },
#     ),
#     "decision_tree": (
#         train_decision_tree,
#         {
#             "min_samples_split": [2, 5, 10, 15, 20],
#         },
#     ),
#     # "xg_boost": (
#     #     train_xgboost,
#     #     {
#     #         "n_estimators": list(range(100, 251, 25)),
#     #         "learning_rate": [0.001, 0.01, 0.05, 0.1],
#     #     },
#     # ),
#     "naive_bayes": (train_naive_bayes, {}),
#     "svm": (
#         train_svm,
#         [
#             {
#                 "kernel": ["rbf", "linear", "sigmoid"],
#                 "class_weight": ["balanced"],
#                 "C": [0.01, 0.05, 0.1, 0.5]
#             },
#             {
#                 "kernel": ["poly"],
#                 "degree": [2, 3, 4, 5],
#                 "class_weight": ["balanced"],
#                 "C": [0.01, 0.05, 0.1, 0.5]
#             }]
#     )
#
# }
#

EVAL_MODELS = {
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
}


def finetune_hyperparams(
    X_train,
    X_test,
    y_train,
    y_test,
    train_func: TrainingFunction,
    params: dict,
    eval_metric: Literal["accuracy", "f1"]
) -> dict:
    def objective(trial: optuna.Trial) -> float:
        test_params = {}
        for param, dist in params.items():
            if callable(dist):
                test_params[param] = dist(trial)
            else:
                test_params[param] = dist
        model = train_func(X_train, y_train, test_params)
        results = evaluate_model(X_test, y_test, model)
        return results[eval_metric]
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=50)
    print(f"Best parameters: {study.best_params}")
    print(f"Best score: {study.best_value}")
    return study.best_params
