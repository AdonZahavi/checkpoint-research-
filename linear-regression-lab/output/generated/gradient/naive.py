from checkpoint import persist
import numpy as np


def run(
    design: np.ndarray, target: np.ndarray, updates: int, rate: float
) -> np.ndarray:
    """Fit least squares. The first column of design represents the intercept."""
    [gradient, residual, step, theta] = (None,) * 4
    theta = np.zeros(design.shape[1])
    with persist.Loader(__file__, locals()) as transaction:
        if transaction:
            [gradient, residual, step, theta] = transaction.move()
        for step in transaction.iterate(range(updates)):  # type: int
            residual = np.dot(design, theta) - target
            gradient = np.dot(design.T, residual) / target.size
            theta = theta - rate * gradient
            transaction.commit(gradient, residual, step, theta)
    return theta
