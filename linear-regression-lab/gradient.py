import numpy as np


def run(design: np.ndarray, target: np.ndarray, updates: int, rate: float) -> np.ndarray:
    """Fit least squares. The first column of design represents the intercept."""
    theta = np.zeros(design.shape[1])
    for step in range(updates):  # type: int
        residual = np.dot(design, theta) - target
        gradient = np.dot(design.T, residual) / target.size
        theta = theta - rate * gradient
    return theta
