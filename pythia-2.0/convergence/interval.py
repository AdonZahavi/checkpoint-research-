"""The experiment of recover.py for different numbers of checkpoints between recalculations."""
import sys

import numpy as np

import recover
import tasks

EVERY = (5, 10, 20, 50, 100, 500, 1000)


def crash_points(task, gap, seed):
    """Five crashes spread over training, at random distances from the last full save."""
    rng = np.random.default_rng([seed, 1000])
    edges = np.linspace(100, tasks.STEPS[task] - recover.AFTER - 1, 6).astype(int)
    # At a multiple of 5 the shortest interval has just saved everything.
    return [int(rng.choice([c for c in range(a, b) if c % 5])) for a, b in zip(edges, edges[1:])]


if __name__ == "__main__":
    tasks.STEPS.update(digits=3000, text=3000)
    recover.GAPS = (1,)
    recover.RULES = {f"every {n:4d}": dict(every=n) for n in EVERY}
    if "--blocks" in sys.argv:
        sys.argv.remove("--blocks")
        recover.RULES = {f"blocks, every {n:4d}": dict(every=n, blocks=True) for n in EVERY}
    recover.crash_points = crash_points
    recover.main()
