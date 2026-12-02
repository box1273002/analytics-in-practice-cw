from pathlib import Path
import joblib
import numpy.typing as npt
from collections.abc import Callable


class ModelWrapper[T]:
    def __init__(self,
                 model: T,
                 predict_method: Callable[[T, npt.NDArray], npt.NDArray]
                 ):
        self.model = model
        self.predict_method = predict_method

    def predict_data(self, X) -> npt.NDArray:
        return self.predict_method(self.model, X)


TrainingFunction = Callable[[npt.NDArray,
                             npt.NDArray, dict], ModelWrapper]


def predict(X: npt.NDArray, model_path: Path):
    model = joblib.load(model_path)
    return model.predict_data(X)
