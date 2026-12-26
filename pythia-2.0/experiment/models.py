"""The seven tested programs that train weights with gradients, and how to measure them.

The programs, data and held-out scores are the ones used to test the original Pythia. They are
read from model-lab/ and linear-regression-lab/ and are not copied or changed.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "pythia-2.0"), str(ROOT / "model-lab")]

from cases import make_case, probabilities  # noqa: E402

SEEDS = (11, 29, 47)
# program: (source file, updates, {weight: [variables saved with it]})
PROGRAMS = {
    "linear": ("linear-regression-lab/gradient.py", 12, {"theta": []}),
    "momentum": ("linear-regression-lab/momentum.py", 12, {"theta": ["velocity"]}),
    "logistic": ("model-lab/logistic.py", 35, {"weights": [], "bias": []}),
    "poly": ("model-lab/poly.py", 35, {"weights": [], "bias": []}),
    "mlp": ("model-lab/mlp.py", 35, {"hidden_weights": [], "output_weights": [],
                                      "hidden_bias": [], "output_bias": []}),
    "lora": ("model-lab/lora.py", 35, {"query_up": [], "query_down": [], "value_up": [], "value_down": []}),
    "dqn": ("model-lab/dqn.py", 300, {"w1": [], "b1": [], "w2": [], "b2": []}),
}
LINEAR = ("linear", "momentum")


def datasets(model):
    # linear-regression-lab/verify.py uses rows x features; model-lab/bench.py uses these labels.
    return ("128x8", "1024x8", "8192x8", "1024x32") if model in LINEAR else ("256", "2048", "8192", "real")


def case(model, dataset, seed):
    steps = PROGRAMS[model][1]
    if model not in LINEAR:
        args, held, answers = make_case(model, dataset, seed, steps)
        return args, held, answers
    rows, features = map(int, dataset.split("x"))
    rng = np.random.default_rng(seed)
    design = np.column_stack((np.ones(rows), rng.normal(size=(rows, features))))
    truth = np.linspace(2.0, -1.5, features + 1)
    held = np.column_stack((np.ones(rows // 4), rng.normal(size=(rows // 4, features))))
    return (design, design @ truth, steps, 0.15), held, held @ truth


def predict(model, result, held):
    if model in LINEAR:
        return held @ result
    return probabilities(model, result, held)


def score(model, prediction, answers):
    """Higher is better: accuracy, R2, or the mean test reward of the DQN."""
    if model == "dqn":
        return float(prediction.mean())
    if model in (*LINEAR, "poly"):
        return float(1 - np.sum((prediction - answers) ** 2) / np.sum((answers - answers.mean()) ** 2))
    return float(np.mean((prediction >= 0.5) == answers))
