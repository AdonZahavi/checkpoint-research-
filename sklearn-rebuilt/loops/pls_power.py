import numpy as np
from sklearn.cross_decomposition import _pls


def new(f):
    return f


@new
def part(parts: tuple, index: int) -> np.ndarray:
    return parts[index]


@new
def first_column(Y: np.ndarray, eps: float) -> np.ndarray:
    return next(col for col in Y.T if np.any(np.abs(col) > eps))


@new
def _pinv2_old(a: np.ndarray) -> np.ndarray:
    return _pls._pinv2_old(a)


def epsilon(X: np.ndarray) -> float:
    return np.finfo(X.dtype).eps


@new
def dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.dot(a, b)


def product(a: np.ndarray, b: np.ndarray) -> float:
    return np.dot(a, b)


def sqrt(a: float) -> float:
    return np.sqrt(a)


def warn() -> None:
    _pls.warnings.warn("Maximum number of iterations reached", _pls.ConvergenceWarning)


def _get_first_singular_vectors_power_method(
    X: np.ndarray, Y: np.ndarray, mode: str = "A", max_iter: int = 500, tol: float = 1e-06,
    norm_y_weights: bool = False
) -> tuple:
    """Return the first left and right singular vectors of X'Y."""
    eps = epsilon(X)
    y_score = first_column(Y, eps)

    x_weights_old = np.ones(X.shape[1]) * 100.0  # init to big value for first convergence check
    X_pinv = X
    Y_pinv = Y
    if mode == "B":
        X_pinv = _pinv2_old(X)
        Y_pinv = _pinv2_old(Y)

    for i in range(max_iter):  # type: int
        if mode == "B":
            x_weights = dot(X_pinv, y_score)
        else:
            x_weights = dot(X.T, y_score) / product(y_score, y_score)

        x_weights = x_weights / (sqrt(product(x_weights, x_weights)) + eps)
        x_score = dot(X, x_weights)

        if mode == "B":
            y_weights = dot(Y_pinv, x_score)
        else:
            y_weights = dot(Y.T, x_score) / product(x_score, x_score)

        if norm_y_weights:
            y_weights = y_weights / (sqrt(product(y_weights, y_weights)) + eps)

        y_score = dot(Y, y_weights) / (product(y_weights, y_weights) + eps)

        x_weights_diff = x_weights - x_weights_old
        if product(x_weights_diff, x_weights_diff) < tol or Y.shape[1] == 1:
            break
        x_weights_old = x_weights

    n_iter = i + 1
    if n_iter == max_iter:
        warn()

    return x_weights, y_weights, n_iter
