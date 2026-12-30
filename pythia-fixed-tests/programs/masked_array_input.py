"""A slice of a masked array cannot be linked, so only what the original saves is saved."""
import numpy as np


def run(table: np.ndarray, n: int) -> float:
    s = 0.0
    for r in range(2):
        part = table[0:2]
        for i in range(n):  # type: int
            part[:] = i
            s = s * 0.5 + table.sum()
            part = table[0:2]
    return s
