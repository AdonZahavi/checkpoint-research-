"""Logistic regression. The rows come from an endless iterator, a few for every update."""
import itertools

import numpy as np
from scipy.special import expit


def run(x: np.ndarray, y: np.ndarray, steps: int, rate: float, batch: int, seed: int) -> np.ndarray:
    np.random.seed(seed)
    weights = np.zeros(x.shape[1])
    stream = itertools.cycle(range(len(y)))
    for step in range(steps):  # type: int
        rows = [row for _, row in zip(range(batch), stream)]
        weights = weights - rate * x[rows].T @ (expit(x[rows] @ weights) - y[rows]) / len(rows)
    return weights
