"""KNOWN LIMIT, and a case where the proposed patch is WORSE than the pinned Pythia.
`b` is a NumPy view of `a`, made again in every update and read after the loop.
The pinned Pythia saves nothing here and restarts correctly (the code before the loop rebuilds
the view). The patch saves `b` because it is read after the loop; pickle restores it as a
separate array, so after a restart from the last save the write through `a` no longer reaches it."""
import numpy as np


def run(n: int) -> np.ndarray:
    """Returns [7, 0, 0]: the write through `a` must be visible through the view `b`."""
    a = np.zeros(3)
    b = a[:]
    for i in range(n):  # type: int
        b = a[:]
    a[0] = 7
    return b
