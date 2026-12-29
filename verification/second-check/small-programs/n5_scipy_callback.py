"""Logistic regression. SciPy solves a small system in every update and reports to a callback."""
from scipy.sparse.linalg import cg
import numpy as np
from scipy.special import expit


def run(x: np.ndarray, y: np.ndarray, steps: int, rate: float, batch: int, seed: int) -> np.ndarray:
    np.random.seed(seed)
    weights = np.zeros(x.shape[1])
    history = []
    for step in range(steps):  # type: int
        probability = expit(x @ weights)
        curvature = x.T @ (x * (probability * (1 - probability))[:, None]) + np.eye(x.shape[1])
        change, _ = cg(curvature, x.T @ (y - probability) - weights, callback=history.append, maxiter=3)
        weights = weights + rate * change
    return np.concatenate([weights, [len(history)]])
