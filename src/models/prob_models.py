import numpy.typing as npt
from sklearn.naive_bayes import GaussianNB
import numpy as np
from models.common import ModelWrapper


def train_naive_bayes(
    train_x: npt.NDArray,
    train_y: npt.NDArray,
    params: dict
) -> ModelWrapper:
    model = GaussianNB(**params)
    model.fit(train_x, train_y)
    return ModelWrapper(
        model,
        lambda model, x: np.asarray(model.predict_proba(x))[:, 1]
    )
