"""Early stopping, exploratory: version 2 with a minimum improvement (0.01), a common option."""
import numpy as np
from scipy.special import expit
from effects import new


@new
def batch_gradient(x: np.ndarray, y: np.ndarray, weights: np.ndarray, step: int, batch: int) -> np.ndarray:
    """Cross-entropy gradient on the next `batch` rows, in a fixed order."""
    rows = np.arange(step * batch, (step + 1) * batch) % x.shape[0]
    return x[rows].T @ (expit(x[rows] @ weights) - y[rows]) / batch


@new
def validation_loss(x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> float:
    margin = x @ weights
    return float((np.logaddexp(0.0, margin) - y * margin).mean())


def run(x: np.ndarray, y: np.ndarray, xv: np.ndarray, yv: np.ndarray,
        steps: int, rate: float, batch: int, patience: int) -> tuple[np.ndarray, float]:
    """Logistic regression with early stopping. Returns the best weights and their validation loss."""
    weights = np.zeros(x.shape[1])
    best = np.zeros(x.shape[1])
    best_loss = 1e30
    wait = 0
    for step in range(steps):  # type: int
        weights = weights - rate * batch_gradient(x, y, weights, step, batch)
        loss = validation_loss(xv, yv, weights)
        # how the loop ends
        if loss < best_loss - 0.01:
            best_loss = loss
            best = weights
            wait = 0
        else:
            wait = wait + 1
            if wait >= patience:
                break
    return best, best_loss
