"""Logistic regression. A list iterator gives the batches, read by an inner loop that stops early."""
import numpy as np
from scipy.special import expit


def run(x: np.ndarray, y: np.ndarray, steps: int, rate: float, batch: int, seed: int) -> np.ndarray:
    np.random.seed(seed)
    weights = np.zeros(x.shape[1])
    stream = iter(np.random.default_rng(seed).integers(0, len(y), size=(3 * steps, batch)))
    for step in range(steps):  # type: int
        for number, rows in enumerate(stream):
            weights = weights - rate * x[rows].T @ (expit(x[rows] @ weights) - y[rows]) / len(rows)
            if number == 1:
                break
    return weights
