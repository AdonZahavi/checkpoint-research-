"""A bug of the pinned Pythia, not fixed: a name is saved before it has a value.
`a` gets its value in the second update. It is needed after the loop, and the last block of the
loop body changes it, so Pythia saves `a` at every update. The first save reads `a` before any
assignment and the instrumented program stops with UnboundLocalError, with no crash involved."""
import numpy as np


def run(x: np.ndarray, n: int) -> int:
    """Returns 7 for n >= 2. `x` is not used."""
    for i in range(n):  # type: int
        if i == 0:
            t = i + 1
        else:
            a = 7
    if n < 2:
        a = 0
    return a
