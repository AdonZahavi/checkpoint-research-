"""Small ordinary training loops for verification/loop_test.py. Every program is a logistic regression with 12 updates."""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def data():
    random = np.random.default_rng(5)
    x = random.normal(size=(48, 12))
    return x, (x[:, 0] + random.normal(size=48) > 0).astype(float)


def one(name):
    def run(seed):
        import importlib
        return importlib.import_module(name).run(*data(), 12, 0.6, 8, seed)
    return run


def twice(seed):
    import n9_same_call_twice as program
    np.random.seed(seed)
    x, y = data()
    return [program.run(x, y, 12, 0.6, 8) for _ in range(2)]


LOOPS = {p.stem: (p.stem, "run", None, one(p.stem)) for p in sorted(HERE.glob("[0-9a-gn]*_*.py"))}
LOOPS["n9_same_call_twice"] = ("n9_same_call_twice", "run", None, twice)


def early_stopping(seed):
    import early_stop_check_in_else as program
    random = np.random.default_rng(seed)
    x, xv = random.normal(size=(48, 12)), random.normal(size=(64, 12))
    true = np.where(np.arange(12) < 3, 1.0, 0.0)
    y, yv = [(random.random(len(m)) < 1 / (1 + np.exp(-1.5 * m @ true))).astype(float) for m in (x, xv)]
    return program.run(x, y, xv, yv, 60, 0.6, 8, 4)


# The original accepts this one and is wrong after the last saves. Strict saves more and is right.
LOOPS["early_stop_check_in_else"] = ("early_stop_check_in_else", "run", None, early_stopping)
