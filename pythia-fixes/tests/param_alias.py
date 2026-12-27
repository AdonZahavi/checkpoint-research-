"""A case where the proposed patch is WORSE than the pinned Pythia (found by the third review).
`b` is a second name for the input array `x`. The loop only rebinds `b`.
The pinned Pythia saves nothing and restarts correctly. The patch saves `b` because it is read
after the loop; a restart from the last save loads `b` as a separate array, so the write through
`x` no longer reaches it. The patch's search for shared objects does not see arguments."""
import numpy as np


def run(x: np.ndarray, n: int) -> float:
    """Returns 7.0: the write through `x` must be visible through `b`. Leaves `x` as it was."""
    b = x
    for i in range(n):  # type: int
        b = x
    x[0] = 7
    result = b[0]
    x[0] = 0
    return result
