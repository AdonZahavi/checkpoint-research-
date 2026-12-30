"""As branch_param, but the loop body has one end. The original saves `b` here too, and is wrong."""
import numpy as np


def run(x: np.ndarray, n: int) -> float:
    """Returns 7.0: the write through `x` must be visible through `b`. Leaves `x` as it was."""
    b = x
    t = 0
    for i in range(n):  # type: int
        if i == 0:
            b = x
        t = t + i
    x[0] = 7
    result = b[0]
    x[0] = 0
    return result + 0 * t
