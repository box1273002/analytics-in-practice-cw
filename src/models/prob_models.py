import numpy.typing as npt
from sklearn.naive_bayes import BernoulliNB
from models.common import ModelWrapper, sklearn_predict_proba
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer


def train_naive_bayes(
    train_x: npt.NDArray,
    train_y: npt.NDArray,
    params: dict
) -> ModelWrapper:
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", BernoulliNB(**params))
    ])
    pipeline.fit(train_x, train_y)

    return ModelWrapper(
        pipeline,
        sklearn_predict_proba
    )
