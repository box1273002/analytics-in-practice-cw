from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import numpy.typing as npt
from models.common import ModelWrapper, sklearn_predict


def train_svm(
    train_x: npt.NDArray,
    train_y: npt.NDArray,
    params: dict
) -> ModelWrapper:
    # TODO Remove the model weighting stuff and do it for all of them.
    model = make_pipeline(StandardScaler(), SVC(**params, random_state=42))
    model = model.fit(train_x, train_y)
    return ModelWrapper(model, sklearn_predict)
