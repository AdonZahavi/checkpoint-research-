"""Control for random_global.py: each mini-batch is drawn from a generator rebuilt from the seed
and the step number (as model-lab/dqn.py does), so nothing outside the function must be saved."""
import numpy as np
from scipy.special import expit
from effects import new


@new
def first_weights(x: np.ndarray, seed: int) -> np.ndarray:
    return np.random.default_rng([seed, 1 << 30]).normal(0.0, 0.1, x.shape[1])


@new
def batch_gradient(x: np.ndarray, y: np.ndarray, weights: np.ndarray, batch: int, seed: int, step: int) -> np.ndarray:
    rows = np.random.default_rng([seed, step]).integers(0, x.shape[0], batch)
    return x[rows].T @ (expit(x[rows] @ weights) - y[rows]) / batch


def run(x: np.ndarray, y: np.ndarray, steps: int, rate: float, batch: int, seed: int) -> np.ndarray:
    """Logistic regression on random mini-batches. Returns the weights."""
    weights = first_weights(x, seed)
    for step in range(steps):  # type: int
        weights = weights - rate * batch_gradient(x, y, weights, batch, seed, step)
    return weights
