from checkpoint import persist
import numpy as np


def run(
    design: np.ndarray, target: np.ndarray, updates: int, rate: float
) -> np.ndarray:
    """Fit least squares with a fixed momentum coefficient."""
    [gradient, residual, step, theta, velocity] = (None,) * 5
    theta = np.zeros(design.shape[1])
    velocity = np.zeros(design.shape[1])
    with persist.Loader(__file__, locals()) as transaction:
        if transaction:
            [gradient, residual, step, theta, velocity] = transaction.move()
        for step in transaction.iterate(range(updates)):  # type: int
            residual = np.dot(design, theta) - target
            gradient = np.dot(design.T, residual) / target.size
            velocity = 0.8 * velocity + gradient
            theta = theta - rate * velocity
            transaction.commit(gradient, residual, step, theta, velocity)
    return theta
