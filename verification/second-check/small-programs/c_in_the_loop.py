"""Mini-batches drawn from NumPy's one global random generator, seeded once at the start."""
import numpy as np
from scipy.special import expit
from effects import new


@new
def first_weights(x: np.ndarray, seed: int) -> np.ndarray:
    np.random.seed(seed)
    return np.random.normal(0.0, 0.1, x.shape[1])


@new
def batch_gradient(x: np.ndarray, y: np.ndarray, weights: np.ndarray, batch: int) -> np.ndarray:
    rows = np.random.randint(0, x.shape[0], batch)
    return x[rows].T @ (expit(x[rows] @ weights) - y[rows]) / batch


def run(x: np.ndarray, y: np.ndarray, steps: int, rate: float, batch: int, seed: int) -> np.ndarray:
    """Logistic regression on random mini-batches. Returns the weights."""
    weights = first_weights(x, seed)
    for step in range(steps):  # type: int
        rows = np.random.randint(0, x.shape[0], batch)
        weights = weights - rate * (x[rows].T @ (expit(x[rows] @ weights) - y[rows]) / batch)
    return weights
