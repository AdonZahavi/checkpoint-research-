"""A case where the proposed patch is WORSE than the pinned Pythia (found by the third review).
The same problem as unbound_else.py, with the assignment in the first branch. The pinned Pythia
does not look at that branch, saves nothing and runs. The patch looks at both branches, saves
`a`, and the first save reads `a` before any assignment: UnboundLocalError in a normal run."""
import numpy as np


def run(x: np.ndarray, n: int) -> int:
    """Returns 0 for n = 3. `x` is not used."""
    for i in range(n):  # type: int
        if i == 1:
            a = 7
        else:
            t = i + 1
    if n != 2:
        a = 0
    return a
