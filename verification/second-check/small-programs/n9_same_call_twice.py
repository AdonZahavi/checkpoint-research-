"""Logistic regression. The same training runs several times in one program, with global random numbers."""
import numpy as np
from scipy.special import expit


def run(x: np.ndarray, y: np.ndarray, steps: int, rate: float, batch: int) -> np.ndarray:
    weights = np.zeros(x.shape[1])
    for step in range(steps):  # type: int
        rows = np.random.randint(0, len(y), size=batch)
        weights = weights - rate * x[rows].T @ (expit(x[rows] @ weights) - y[rows]) / len(rows)
    return weights
