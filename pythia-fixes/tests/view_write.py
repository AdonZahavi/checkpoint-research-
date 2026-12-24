"""KNOWN LIMIT, not fixed: `b` is a NumPy view of `a` (same memory, different object).
Pickle saves the two as separate arrays, so a restart breaks the link."""
import numpy as np


def run(n: int) -> np.ndarray:
    """Returns [n - 1, 0, 0]: every write through `b` must be visible through `a`."""
    a = np.zeros(3)
    b = a[:]
    for i in range(n):  # type: int
        b[0] = i
    return a
