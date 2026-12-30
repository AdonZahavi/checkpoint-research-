"""As work_array, without the outer loop. The original saves `buf` here."""
import numpy as np


def run(n: int, size: int) -> float:
    s = 0.0
    buf = np.zeros(size)
    for i in range(n):  # type: int
        buf[:] = i
        s = s * 0.5 + buf.sum()
    return s
