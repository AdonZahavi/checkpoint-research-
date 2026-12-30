import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import _theil_sen


def new(f):
    return f


@new
def _modified_weiszfeld_step(X: np.ndarray, x_old: np.ndarray) -> np.ndarray:
    return _theil_sen._modified_weiszfeld_step(X, x_old)


@new
def median(X: np.ndarray) -> np.ndarray:
    return np.median(X.ravel(), keepdims=True)


def warn_not_converged(max_iter: int) -> None:
    warnings.warn(
        "Maximum number of iterations {max_iter} reached in "
        "spatial median for TheilSen regressor."
        "".format(max_iter=max_iter),
        ConvergenceWarning,
    )


def _spatial_median(X: np.ndarray, max_iter: int = 300, tol: float = 1.0e-3) -> tuple:
    """Spatial median (L1 median)."""
    if X.shape[1] == 1:
        return 1, median(X)

    tol **= 2  # We are computing the tol on the squared norm
    spatial_median_old = np.mean(X, axis=0)

    for n_iter in range(max_iter):  # type: int
        spatial_median = _modified_weiszfeld_step(X, spatial_median_old)
        if np.sum((spatial_median_old - spatial_median) ** 2) < tol:
            break
        else:
            spatial_median_old = spatial_median
    else:
        warn_not_converged(max_iter)
    return n_iter, spatial_median
