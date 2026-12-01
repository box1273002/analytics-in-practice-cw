from typing import Callable
import numpy.typing as npt
from sklearn.model_selection import train_test_split
from models.tree_models import train_random_forest, train_decision_tree, train_xgboost
from sklearn.metrics import accuracy_score, precision_recall_curve
from itertools import product
from typing import Dict

EVAL_MODELS = [
    ("random_forest", train_random_forest, {
        "n_estimators": list(range(100,251,25))
    }),
    ("decision_tree", train_decision_tree,{}),
    ("xg_boost", train_xgboost,{
        "n_estimators": list(range(100,251,25)),
        "learning_rate": [0.001, 0.01, 0.05, 0.1]
    })
]

def get_model_statistics(y_true, y_pred) -> Dict:
    pass

def evaluate_models(X: npt.NDArray, y: npt.NDArray):
    # Splitting between training and (test + eval)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    X_test, X_eval, y_test, y_eval = train_test_split(
        X_test, y_test, test_size=0.5, random_state=42, stratify=y_test
    )

    results = []
    for name, train, opts in EVAL_MODELS:
        if opts:
            keys = opts.keys()
            param_combinations = [
                dict(zip(keys, values))
                for values in product(*opts.values())
            ]
        else:
            param_combinations = [{}]
        for params in param_combinations:
            print(f"Training {name}, Params: {params}")
            results.append(
                {
                    "model": name,
                    "predictions": train(X_train, y_train, X_test, params),
                    **params,
                }
            )
    print(results)

    
