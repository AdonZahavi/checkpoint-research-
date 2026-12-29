"""Logistic regression. A check of one entry in the table of library calls of Pythia 1.5."""
import numpy as np
import scipy.stats
from scipy.special import expit


def run(x: np.ndarray, y: np.ndarray, steps: int, rate: float, batch: int, seed: int) -> np.ndarray:
    np.random.seed(seed)
    weights = np.zeros(x.shape[1])
    scale = np.full(x.shape[1], np.nan)
    for step in range(steps):  # type: int
        weights = weights - rate * np.where(np.isnan(scale), 1.0, 0.1) * (x.T @ (expit(x @ weights) - y) / len(y))
        np.nan_to_num(scale, copy=False)
    return weights
