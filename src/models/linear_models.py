from sklearn.impute import SimpleImputer
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import numpy.typing as npt
from models.common import ModelWrapper, sklearn_predict


def train_svm(
    train_x: npt.NDArray,
    train_y: npt.NDArray,
    params: dict
) -> ModelWrapper:
    # TODO Remove the model weighting stuff and do it for all of them.
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", SVC(**params, random_state=42))
    ])
    pipeline = pipeline.fit(train_x, train_y)
    return ModelWrapper(pipeline, sklearn_predict)
