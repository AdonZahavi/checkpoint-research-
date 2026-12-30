"""Fix 2 saves `b`, a second name for the input `x`. A copy of it would be wrong after a restart."""
import numpy as np


def run(x: np.ndarray, n: int) -> float:
    """The write through `x` must be visible through `b`. The original does not save `b`, and is right."""
    t = 0
    for k in range(2):
        b = x
        for i in range(n):  # type: int
            x[0] = i + 7
            t = (t * 3 + b[0]) % 1009
            b = x
    return t
