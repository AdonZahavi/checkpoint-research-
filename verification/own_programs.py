"""Our own five training programs, with the type notes that the original Pythia needs.

LOOPS: name -> (module, function, line of the loop or None if it has the mark `# type: int`, run)
`run(seed)` starts the training and returns its result. It must give the same result every time.
"""
import importlib
import os
from pathlib import Path
import sys

import numpy as np

ROWS = int(os.environ.get("ROWS", "600"))         # set it higher for larger data
REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "model-lab"), str(REPO / "linear-regression-lab")]


def model(name, steps):
    def run(seed):
        from cases import make_case
        return importlib.import_module(name).run(*make_case(name, str(ROWS), seed, steps)[0])
    return run


def regression(name):
    def run(seed):
        design = np.column_stack((np.ones(ROWS), np.random.default_rng(seed).normal(size=(ROWS, 6))))
        return importlib.import_module(name).run(design, design @ np.linspace(2.0, -1.5, 7), 12, 0.15)
    return run


LOOPS = {
    "gradient": ("gradient", "run", None, regression("gradient")),
    "momentum": ("momentum", "run", None, regression("momentum")),
    "forest": ("forest", "run", None, model("forest", 6)),
    "gmm": ("gmm", "run", None, model("gmm", 10)),
    "mlp": ("mlp", "run", None, model("mlp", 10)),
}
