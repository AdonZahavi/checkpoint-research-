"""As work_array, but every update changes one number. The original does not save `buf`, and is wrong."""
import numpy as np


def run(n: int, size: int) -> float:
    s = 0.0
    for r in range(2):
        buf = np.zeros(size)
        for i in range(n):  # type: int
            buf[i] = i + 1
            s = s * 0.5 + buf.sum()
    return s
