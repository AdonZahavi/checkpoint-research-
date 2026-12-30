"""Fix 2 saves `b`, a slice of an input that holds Python objects."""
import numpy as np


def run(x: np.ndarray, n: int) -> float:
    t = 0.0
    for k in range(3):
        b = x[1:]
        for i in range(n):  # type: int
            x[1] = i + 7
            t = (t * 3 + b[0]) % 1009
            b = x[1:]
    return t
