"""The loop fills `buf` again in every update. The original does not save it, and is right by luck."""
import numpy as np


def run(n: int, size: int) -> float:
    s = 0.0
    for r in range(2):
        buf = np.zeros(size)
        for i in range(n):  # type: int
            buf[:] = i
            s = s * 0.5 + buf.sum()
    return s
