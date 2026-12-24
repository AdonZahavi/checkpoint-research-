import numpy as np


def run(x: np.ndarray, steps: int) -> tuple[np.ndarray]:
    total = x * 1.0
    total = x * 0.0
    for step in range(steps):  # type: int
        total = total + x
    return (total,)
