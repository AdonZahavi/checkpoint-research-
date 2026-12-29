"""Logistic regression. A check of one entry in the table of library calls of Pythia 1.5."""
import numpy as np
import scipy.stats
from scipy.special import expit


class Optimizer:
    def __init__(self, rate):
        self.rate, self.velocity = rate, 0.0

    def update(self, parameter, gradient):
        self.velocity = 0.8 * self.velocity + gradient
        parameter -= self.rate * self.velocity


def run(x: np.ndarray, y: np.ndarray, steps: int, rate: float, batch: int, seed: int) -> np.ndarray:
    np.random.seed(seed)
    weights = np.zeros(x.shape[1])
    optimizer = Optimizer(rate)
    for step in range(steps):  # type: int
        optimizer.update(weights, x.T @ (expit(x @ weights) - y) / len(y))
    return weights
