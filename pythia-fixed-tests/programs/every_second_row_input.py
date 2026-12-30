"""The input is every second row of a bigger table, so its memory has gaps."""
import numpy as np


def run(table: np.ndarray, steps: int, rounds: int) -> float:
    score = 0.0
    for r in range(rounds):
        part = table[0:2]
        for s in range(steps):  # type: int
            part[:] = s
            score = score * 0.5 + table.sum()
            part = table[0:2]
    return score
