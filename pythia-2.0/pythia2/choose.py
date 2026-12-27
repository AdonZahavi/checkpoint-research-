"""Decide, at each checkpoint, which weights to save.

Every weight has its own probability p. Every `every` checkpoints all weights are saved and p is
recalculated from how far each weight moves per update. With plain gradient descent that movement
is learning rate x gradient, so a large gradient gives a high p. Between recalculations p is fixed.

The other rules exist to be compared with this one. "fixed", "uniform" and "drift" save, on
average, as many weights as the probabilities would, so only the choice of weights differs.
"""
from dataclasses import dataclass

import numpy as np

CHANCE, FIXED, UNIFORM, DRIFT = "chance", "fixed", "uniform", "drift"
ALL, EXACT = "all", "exact"
ERROR = "error"  # blocks only: see ErrorChooser
RULES = (CHANCE, FIXED, UNIFORM, DRIFT, ALL, EXACT, ERROR)
SKIP = "skip"


@dataclass(frozen=True)
class Settings:
    rule: str = CHANCE
    every: int = 10          # checkpoints between recalculations (for "exact": between saves)
    signal: str = "latest"   # "latest" update at the recalculation, or mean over the "window" before it
    scale: float = 0.01      # a weight moving 1% of its array's typical size per update gets `high`
    low: float = 0.1
    high: float = 0.9
    seed: int = 0
    gap: int = 1             # updates between checkpoints; movement is measured across this gap
    limit: float = 1e-5      # "error" only: the expected change in loss that old copies may cause
    batch: int = 1           # "error" only: training examples per update
    square: int = 1          # "error" only: which follower is the average squared gradient (Adam's v)

    def __post_init__(self):
        if self.rule not in RULES or self.signal not in ("latest", "window"):
            raise ValueError(f"unknown rule or signal: {self.rule}, {self.signal}")
        if self.every < 1 or self.gap < 1 or self.scale <= 0 or self.limit <= 0 or not 0 <= self.low <= self.high <= 1:
            raise ValueError("need every >= 1, gap >= 1, scale > 0, limit > 0 and 0 <= low <= high <= 1")


def largest(values, count):
    mask = np.zeros(values.size, dtype=bool)
    if count:
        mask[np.argpartition(-values, min(count, values.size) - 1)[:count]] = True
    return mask


class Chooser:
    def __init__(self, settings, sizes):
        if settings.rule == ERROR:
            raise ValueError("the error rule needs the blocks runtime")
        self.settings = settings
        self.edges = np.cumsum([0, *sizes])
        self.probability = None

    def start(self, weights):
        """`weights`: the values before the next update. The next checkpoint saves everything."""
        self.previous = weights.copy()
        self.moved = 0
        self.updates = 0
        self.age = None

    def recalculate(self, weights, step):
        signal = step if self.settings.signal == "latest" else self.moved / self.updates
        size = np.empty(weights.size)
        for left, right in zip(self.edges, self.edges[1:]):
            size[left:right] = np.sqrt(np.mean(np.square(weights[left:right], dtype=float)))
        with np.errstate(divide="ignore", invalid="ignore"):
            strength = signal / size
        # An unmoved weight in an all-zero array is settled. Anything else undefined is not.
        strength[signal == 0] = 0
        strength = np.nan_to_num(strength, nan=np.inf, posinf=np.inf)
        s = self.settings
        self.probability = s.low + (s.high - s.low) * np.minimum(1, strength / s.scale)
        if s.rule in (FIXED, DRIFT):
            self.budget = int(round(self.probability.sum()))
        if s.rule == FIXED:
            self.top = largest(strength, self.budget)
        if s.rule == DRIFT:
            self.size = np.where(size > 0, size, 1)

    def choose(self, index, weights):
        """None: save everything. SKIP: write nothing. Otherwise a mask of the weights to save."""
        s = self.settings
        if s.rule == ALL:
            return None
        recalculate = self.age is None or self.age + 1 >= s.every
        self.age = 0 if recalculate else self.age + 1
        window = s.signal == "window"
        step = np.abs(weights - self.previous) if window or (recalculate and s.rule != EXACT) else None
        if window:
            self.moved = self.moved + step
            self.updates += 1
        # The older values are needed only if the next call measures how far the weights moved.
        self.previous = weights.copy() if window or (self.age + 1 >= s.every and s.rule != EXACT) else None
        if recalculate:
            if s.rule != EXACT:
                self.recalculate(weights, step)
                self.moved, self.updates = 0, 0
                if s.rule == DRIFT:
                    self.saved = weights.copy()
            return None
        if s.rule == EXACT:
            return SKIP
        if s.rule == FIXED:
            return self.top
        if s.rule == DRIFT:
            mask = largest(np.abs(weights - self.saved) / self.size, self.budget)
            self.saved[mask] = weights[mask]
            return mask
        # A generator of its own: drawing from the program's would change the training.
        draw = np.random.default_rng([s.seed, index]).random(weights.size)
        return draw < (self.probability if s.rule == CHANCE else self.probability.mean())
