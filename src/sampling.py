import numpy.typing as npt
from sklearn.model_selection import train_test_split
from typing import Literal
from imblearn.over_sampling import RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler


DataPairs = tuple[npt.NDArray, npt.NDArray]


def split_and_balance_data(
        X: npt.NDArray,
        y: npt.NDArray,
        method: Literal["oversampling", "undersampling"] | None = None
) -> tuple[DataPairs, DataPairs, DataPairs]:
    # Splitting between training and (test + eval)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    X_test, X_eval, y_test, y_eval = train_test_split(
        X_test, y_test, test_size=0.5, random_state=42, stratify=y_test
    )
    match method:
        case "oversampling":
            sampler = RandomOverSampler(random_state=42)
            X_sampled, y_sampled = sampler.fit_resample(X_train, y_train)
        case "undersampling":
            sampler = RandomUnderSampler(random_state=42)
            X_sampled, y_sampled = sampler.fit_resample(X_train, y_train)
        case _:
            X_sampled, y_sampled = X_train, y_train
    return (X_sampled, y_sampled), (X_test, y_test), (X_eval, y_eval)
