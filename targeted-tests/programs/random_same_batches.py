"""Matched control for random_global.py: the same first weights and the same mini-batches, but all rows
are drawn before the loop from a generator of the function's own, and each update reads its rows by step."""
import numpy as np
from scipy.special import expit
from effects import new


@new
def first_weights(x: np.ndarray, seed: int) -> np.ndarray:
    return np.random.RandomState(seed).normal(0.0, 0.1, x.shape[1])


@new
def all_rows(x: np.ndarray, seed: int, steps: int, batch: int) -> np.ndarray:
    generator = np.random.RandomState(seed)
    generator.normal(0.0, 0.1, x.shape[1])           # the draws that first_weights used
    return np.stack([generator.randint(0, x.shape[0], batch) for _ in range(steps)])


@new
def batch_gradient(x: np.ndarray, y: np.ndarray, weights: np.ndarray, batch: int, table: np.ndarray, step: int) -> np.ndarray:
    rows = table[step]
    return x[rows].T @ (expit(x[rows] @ weights) - y[rows]) / batch


def run(x: np.ndarray, y: np.ndarray, steps: int, rate: float, batch: int, seed: int) -> np.ndarray:
    """Logistic regression on random mini-batches. Returns the weights."""
    weights = first_weights(x, seed)
    table = all_rows(x, seed, steps, batch)
    for step in range(steps):  # type: int
        weights = weights - rate * batch_gradient(x, y, weights, batch, table, step)
    return weights
