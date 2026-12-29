"""Logistic regression. Every epoch goes over a data loader of our own, which shuffles with its own generator."""
import numpy as np
from scipy.special import expit


class Batches:
    def __init__(self, count, size, seed):
        self.count, self.size, self.random = count, size, np.random.default_rng(seed)

    def __iter__(self):
        order = self.random.permutation(self.count)
        return iter([order[k:k + self.size] for k in range(0, self.count, self.size)])


def run(x: np.ndarray, y: np.ndarray, steps: int, rate: float, batch: int, seed: int) -> np.ndarray:
    np.random.seed(seed)
    weights = np.zeros(x.shape[1])
    batches = Batches(len(y), batch, seed)
    for step in range(steps):  # type: int
        for rows in batches:
            weights = weights - rate * x[rows].T @ (expit(x[rows] @ weights) - y[rows]) / len(rows)
    return weights
