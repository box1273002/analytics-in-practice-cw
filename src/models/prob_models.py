import numpy.typing as npt
from sklearn.naive_bayes import GaussianNB
import numpy as np


def train_naive_bayes(
    train_x: npt.NDArray, train_y: npt.NDArray, test_x: npt.NDArray, params: dict
) -> npt.NDArray:
    model = GaussianNB(**params)
    model.fit(train_x,train_y)
    return np.asarray(model.predict_proba(test_x))[:,1]

