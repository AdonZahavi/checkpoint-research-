"""Two names for one array. The loop rebinds only `b`; `a` is changed after the loop."""
import numpy as np


def run(n: int) -> np.ndarray:
    """Returns [7, 0, 0]: the write through `a` must be visible through `b`."""
    a = np.zeros(3)
    b = a
    for i in range(n):  # type: int
        b = a
    a[0] = 7
    return b
