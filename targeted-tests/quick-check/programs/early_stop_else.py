"""Gradient descent that keeps the weights with the best validation loss (check, then a patience counter in else)."""
import numpy as np
from effects import new


@new
def gradient(x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return x.T @ (x @ weights - y) / x.shape[0]


@new
def validation_loss(xv: np.ndarray, yv: np.ndarray, weights: np.ndarray) -> float:
    return float(((xv @ weights - yv) ** 2).mean())


def run(x: np.ndarray, y: np.ndarray, xv: np.ndarray, yv: np.ndarray, steps: int, rate: float) -> tuple[np.ndarray, np.ndarray]:
    """Returns the best weights and the last weights."""
    weights = np.zeros(1)
    best = np.zeros(1)
    best_loss = 1e30
    wait = 0
    for step in range(steps):  # type: int
        weights = weights - rate * gradient(x, y, weights)
        loss = validation_loss(xv, yv, weights)
        if loss < best_loss:
            best_loss = loss
            best = weights
        else:
            wait = wait + 1
    return best, weights
