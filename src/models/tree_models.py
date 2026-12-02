from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import numpy as np
import numpy.typing as npt
from typing import Dict
from models.common import ModelWrapper, sklearn_predict_proba


def train_decision_tree(
    train_x: npt.NDArray,
    train_y: npt.NDArray,
    params: Dict
) -> ModelWrapper:
    """ """
    model = DecisionTreeClassifier(random_state=42, **params)
    model = model.fit(train_x, train_y)
    return ModelWrapper(
        model,
        sklearn_predict_proba
    )


def train_random_forest(
    train_x: npt.NDArray,
    train_y: npt.NDArray,
    params: Dict
) -> ModelWrapper:
    model = RandomForestClassifier(random_state=42, **params)
    model = model.fit(train_x, train_y)
    return ModelWrapper(
        model,
        sklearn_predict_proba
    )


def train_xgboost(
    train_x: npt.NDArray,
    train_y: npt.NDArray,
    params: Dict
) -> ModelWrapper:
    model = XGBClassifier(**params)
    model.fit(train_x, train_y)
    return ModelWrapper(
        model,
        sklearn_predict_proba
    )
