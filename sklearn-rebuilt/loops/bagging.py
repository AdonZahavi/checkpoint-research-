import numpy as np
from sklearn.ensemble._bagging import _parallel_build_estimators as original


def new(f):
    return f


@new
def part(parts: tuple, index: int) -> np.ndarray:
    return parts[index]


# The original loop builds, samples and fits one model with many calls on objects that have no type
# notes in Pythia. All of them are in this helper, which calls the original function for one model.
@new
def one_estimator(ensemble, X: np.ndarray, y: np.ndarray, seeds: np.ndarray, i: int, check_input: bool,
                  fit_params) -> tuple:
    models, features = original(1, ensemble, X, y, seeds[i : i + 1], 1, 0, check_input, fit_params)
    return models[0], features[0]


def _parallel_build_estimators(
    n_estimators: int, ensemble: object, X: np.ndarray, y: np.ndarray, seeds: np.ndarray, check_input: bool,
    fit_params: object
) -> tuple:
    """Private function used to build a batch of estimators within a job."""
    estimators = list[np.ndarray]()
    estimators_features = list[np.ndarray]()

    for i in range(n_estimators):  # type: int
        parts = one_estimator(ensemble, X, y, seeds, i, check_input, fit_params)
        estimators.append(part(parts, 0))
        estimators_features.append(part(parts, 1))

    return estimators, estimators_features
