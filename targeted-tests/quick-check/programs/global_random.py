"""Mini-batch SGD that draws its batches from NumPy's one global random generator."""
import numpy as np
from effects import new


@new
def start(x: np.ndarray) -> np.ndarray:
    np.random.seed(7)
    return np.zeros(1)


@new
def batch_gradient(x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> np.ndarray:
    rows = np.random.randint(0, x.shape[0], 8)
    return x[rows].T @ (x[rows] @ weights - y[rows]) / 8


def run(x: np.ndarray, y: np.ndarray, xv: np.ndarray, yv: np.ndarray, steps: int, rate: float) -> tuple[np.ndarray, np.ndarray]:
    """Returns the weights twice."""
    weights = start(x)
    for step in range(steps):  # type: int
        weights = weights - rate * batch_gradient(x, y, weights)
    return weights, weights
