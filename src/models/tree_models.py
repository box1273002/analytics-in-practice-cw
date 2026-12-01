from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import numpy as np
import numpy.typing as npt
from typing import Dict


def train_decision_tree(
    train_x: npt.NDArray, train_y: npt.NDArray, test_x: npt.NDArray, params: Dict
) -> npt.NDArray:
    """ """
    model = DecisionTreeClassifier(random_state=42,**params)
    model = model.fit(train_x, train_y)
    return np.asarray(model.predict_proba(test_x))[:,1]


def train_random_forest(
    train_x: npt.NDArray, train_y: npt.NDArray, test_x: npt.NDArray, params: Dict
) -> npt.NDArray:
    model = RandomForestClassifier(random_state=42,**params)
    model = model.fit(train_x, train_y)
    return np.asarray(model.predict_proba(test_x))[:,1]


def train_xgboost(
    train_x: npt.NDArray, train_y: npt.NDArray, test_x: npt.NDArray, params: Dict
) -> npt.NDArray:
    model = XGBClassifier(**params)
    model.fit(train_x, train_y)
    return model.predict_proba(test_x)[:,1]
