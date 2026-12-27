import numpy as np


def run(x: np.ndarray, steps: int) -> tuple[np.ndarray, np.ndarray]:
    """`last` is rebuilt in every update and read only after the loop (like ALS's users)."""
    total = np.zeros(3)
    last = np.zeros(3)
    for step in range(steps):  # type: int
        last = x * 2.0
        total = total + last
    return total, last
