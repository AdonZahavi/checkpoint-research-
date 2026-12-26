"""Gradient boosting with one-split trees: each update fits a stump to the residuals."""
import numpy as np
from effects import new


@new
def fit_stump(x: np.ndarray, residual: np.ndarray, step: int) -> np.ndarray:
    column = step % x.shape[1]
    split = float(np.median(x[:, column]))
    left = x[:, column] <= split
    return np.array([column, split, residual[left].mean(), residual[~left].mean()])


@new
def stump_values(x: np.ndarray, stump: np.ndarray) -> np.ndarray:
    return np.where(x[:, int(stump[0])] <= stump[1], stump[2], stump[3])


def run(x: np.ndarray, y: np.ndarray, xv: np.ndarray, yv: np.ndarray, steps: int, rate: float) -> tuple[np.ndarray, np.ndarray]:
    """Returns the last stump and the fitted values."""
    fitted = np.zeros(x.shape[0])
    stumps = np.zeros((steps, 4))
    for step in range(steps):  # type: int
        residual = y - fitted
        stump = fit_stump(x, residual, step)
        update = stump_values(x, stump)
        fitted = fitted + rate * update
        stumps[step] = stump
    return stumps, fitted
