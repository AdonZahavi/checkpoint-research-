import numpy as np


def run(x: np.ndarray, steps: int) -> tuple[np.ndarray]:
    """Same as no_docstring.py, with a docstring."""
    total = x * 0.0
    for step in range(steps):  # type: int
        total = total + x
    return (total,)
