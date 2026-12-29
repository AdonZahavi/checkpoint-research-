"""Logistic regression. A learning rate that decays each time a with block ends."""
import numpy as np
from scipy.special import expit


class Decay:
    def __init__(self, rate):
        self.rate = rate

    def __enter__(self):
        return self.rate

    def __exit__(self, *error):
        self.rate *= 0.8


def run(x: np.ndarray, y: np.ndarray, steps: int, rate: float, batch: int, seed: int) -> np.ndarray:
    np.random.seed(seed)
    weights = np.zeros(x.shape[1])
    decay = Decay(rate)
    for step in range(steps):  # type: int
        with decay as now:
            weights = weights - now * x.T @ (expit(x @ weights) - y) / len(y)
    return weights
