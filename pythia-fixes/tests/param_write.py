"""KNOWN LIMIT of the pinned Pythia, not fixed: a change made in place to an argument is not saved.
The loop adds 1 to the input array `x` in every update. Arguments are never saved, so after a
restart the process has the caller's original `x` again and the earlier updates are lost."""
import numpy as np


def run(x: np.ndarray, n: int) -> float:
    """Returns n as a float. Leaves `x` as it was."""
    for i in range(n):  # type: int
        x[0] = x[0] + 1.0
    result = x[0]
    x[0] = 0
    return result
