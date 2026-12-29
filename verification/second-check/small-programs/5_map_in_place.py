"""Logistic regression. A check of one entry in the table of library calls of Pythia 1.5."""
import numpy as np
import scipy.stats
from scipy.special import expit


def change(parameter, gradient):
    parameter -= 0.6 * gradient


def run(x: np.ndarray, y: np.ndarray, steps: int, rate: float, batch: int, seed: int) -> np.ndarray:
    np.random.seed(seed)
    weights = np.zeros(x.shape[1])
    parameters = [weights]
    for step in range(steps):  # type: int
        list(map(change, parameters, [x.T @ (expit(x @ weights) - y) / len(y)]))
    return weights
