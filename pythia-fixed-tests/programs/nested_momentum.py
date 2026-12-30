"""Case 2 in training code: gradient descent with momentum and warm restarts. Every round starts again
with velocity zero, so `velocity` is needed by the next update but not after the marked loop."""
import numpy as np
from effects import new


@new
def zeros(x: np.ndarray) -> np.ndarray:
    return np.zeros(x.shape[1])


@new
def faster(x: np.ndarray, y: np.ndarray, weights: np.ndarray, velocity: np.ndarray) -> np.ndarray:
    """The new velocity, from the gradient of least squares."""
    return 0.9 * velocity - x.T @ (x @ weights - y) / len(x)


@new
def moved(weights: np.ndarray, velocity: np.ndarray, rate: float) -> np.ndarray:
    return weights + rate * velocity


def run(x: np.ndarray, y: np.ndarray, rounds: int, updates: int) -> np.ndarray:
    """The weights after all rounds."""
    weights = zeros(x)
    for r in range(rounds):
        velocity = zeros(x)
        for i in range(updates):  # type: int
            velocity = faster(x, y, weights, velocity)
            weights = moved(weights, velocity, 0.1)
    return weights
