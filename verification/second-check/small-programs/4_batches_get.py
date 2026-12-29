"""Logistic regression. A check of one entry in the table of library calls of Pythia 1.5."""
import numpy as np
import scipy.stats
from scipy.special import expit


class Batches:
    def __init__(self, size, rows):
        self.size, self.rows, self.position = size, rows, 0

    def get(self):
        rows = np.arange(self.position, self.position + self.size) % self.rows
        self.position += self.size
        return rows


def run(x: np.ndarray, y: np.ndarray, steps: int, rate: float, batch: int, seed: int) -> np.ndarray:
    np.random.seed(seed)
    weights = np.zeros(x.shape[1])
    batches = Batches(batch, len(y))
    for step in range(steps):  # type: int
        rows = batches.get()
        weights = weights - rate * x[rows].T @ (expit(x[rows] @ weights) - y[rows]) / batch
    return weights
