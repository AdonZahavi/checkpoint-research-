import numpy as np
from sklearn.cluster import _bicluster


def new(f):
    return f


@new
def part(parts: tuple, index: int) -> np.ndarray:
    return parts[index]


@new
def make_nonnegative(X: np.ndarray) -> np.ndarray:
    return _bicluster.make_nonnegative(X)


@new
def _scale_normalize(X: np.ndarray) -> tuple:
    return _bicluster._scale_normalize(X)


def norm(X: np.ndarray) -> float:
    return _bicluster.norm(X)


def _bistochastic_normalize(X: np.ndarray, max_iter: int = 1000, tol: float = 1e-5) -> np.ndarray:
    """Normalize rows and columns of X simultaneously. For dense input."""
    X = make_nonnegative(X)
    X_scaled = X
    for _ in range(max_iter):  # type: int
        parts = _scale_normalize(X_scaled)
        X_new = part(parts, 0)
        dist = norm(X_scaled - X_new)
        X_scaled = X_new
        if dist < tol:
            break
    return X_scaled
