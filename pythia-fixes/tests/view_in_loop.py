"""KNOWN LIMIT, not fixed: a write through a slice is not seen as a change of the base array.
`b` is a view of `a` made inside the loop; the loop changes `a` only through `b`."""
import numpy as np


def run(n: int) -> np.ndarray:
    """Returns [n - 1, 0, 0]."""
    a = np.zeros(3)
    for i in range(n):  # type: int
        b = a[:]
        b[0] = i
    return a
