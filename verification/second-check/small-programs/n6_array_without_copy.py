"""Logistic regression. np.array(..., copy=False) gives the same memory, which is then changed in place."""
import numpy as np
from scipy.special import expit


def run(x: np.ndarray, y: np.ndarray, steps: int, rate: float, batch: int, seed: int) -> np.ndarray:
    np.random.seed(seed)
    weights = np.zeros(x.shape[1])
    velocity = np.zeros(x.shape[1])
    for step in range(steps):  # type: int
        now = np.array(velocity, copy=False)
        now *= 0.8
        now += x.T @ (expit(x @ weights) - y) / len(y)
        weights = weights - rate * velocity
    return weights
