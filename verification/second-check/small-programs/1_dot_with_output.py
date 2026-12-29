"""Logistic regression. A check of one entry in the table of library calls of Pythia 1.5."""
import numpy as np
import scipy.stats
from scipy.special import expit


def run(x: np.ndarray, y: np.ndarray, steps: int, rate: float, batch: int, seed: int) -> np.ndarray:
    np.random.seed(seed)
    weights = np.zeros(x.shape[1])
    prediction = np.zeros(len(y))
    for step in range(steps):  # type: int
        weights = weights - rate * x.T @ (expit(prediction) - y) / len(y)
        x.dot(weights, prediction)
    return weights
