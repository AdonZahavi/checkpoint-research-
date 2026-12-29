"""Logistic regression. A dict of weights is copied with .copy(), which keeps the same arrays inside."""
import numpy as np
from scipy.special import expit


def run(x: np.ndarray, y: np.ndarray, steps: int, rate: float, batch: int, seed: int) -> np.ndarray:
    np.random.seed(seed)
    weights = np.zeros(x.shape[1])
    model = {'weights': weights}
    current = model.copy()
    for step in range(steps):  # type: int
        current['weights'] -= rate * x.T @ (expit(x @ current['weights']) - y) / len(y)
    return model['weights']
