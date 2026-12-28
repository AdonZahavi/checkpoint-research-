"""Known limit: arguments are never saved, so a saved second name for one loses its link."""
import numpy as np


def run(x: np.ndarray, n: int) -> float:
    """Returns 7.0: the write through `x` must be visible through `b`. Leaves `x` as it was."""
    b = x
    for i in range(n):  # type: int
        if i == 0:
            b = x
        else:
            t = i + 1
    x[0] = 7
    result = b[0]
    x[0] = 0
    return result
