"""Where the time of a checkpoint goes, for the original Pythia and for 2.0 without a minimum.

First with made-up weights of different sizes, then inside the two real trainings. Needs an idle machine.
"""
import contextlib
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import cost
import tasks
from pythia2 import blocks
from pythia2.choose import Settings

SHARES = (0.02, 0.15, 1.0)


def timed(module, name, into):
    real = getattr(module, name)

    def wrapper(self, *args):
        start = time.perf_counter()
        result = real(self, *args)
        into.append((time.perf_counter() - start, result is None))
        return result
    setattr(module, name, wrapper)


def summary(commits, choices, skip):
    """Milliseconds: an ordinary checkpoint, one with a recalculation, the mean, and the choosing alone."""
    commits, choices = commits[skip:-1], choices[skip:-1]
    ms = lambda values: 1000 * statistics.mean(values) if values else None
    full = [bool(c[1]) for c in choices]
    return dict(mean=ms([c for c, _ in commits]),
                ordinary=ms([c for (c, _), f in zip(commits, full) if not f]) if choices else None,
                recalculating=ms([c for (c, _), f in zip(commits, full) if f]) if choices else None,
                choosing=ms([c for c, _ in choices]))


def main(out):
    from checkpoint import persist as original

    out, rows, first, second, choices = Path(out).resolve(), [], [], [], []
    timed(original.Loader, "commit", first)
    timed(blocks.Loader, "commit", second)
    timed(blocks.ErrorChooser, "choose", choices)
    with tempfile.TemporaryDirectory() as root, contextlib.chdir(root), \
            contextlib.redirect_stderr(open(os.devnull, "w")):
        tempfile.tempdir = os.environ["PYTHIA2_DIR"] = root
        for size in (1_000, 10_000, 100_000, 1_000_000, 5_000_000):
            count = 302
            rng = np.random.default_rng(1)
            start = rng.normal(size=size).astype(np.float32)
            m, v = start.copy(), np.ones(size, np.float32)
            steps = [np.float32(0.001) * rng.choice([-1, 1], size).astype(np.float32) for _ in range(2)]
            for method in ("original", *SHARES):
                first.clear(), second.clear(), choices.clear()
                w = start.copy()
                if method == "original":
                    loader = original.Loader(__file__, {"size": size})
                    loader.__enter__()
                else:
                    # All weights move alike, so this limit gives exactly this share.
                    limit = 0.5 * size * 1e-6 * (1 - method) / method or 1e-30
                    blocks.Loader.settings = Settings(rule="error", every=100, limit=limit)
                    loader = blocks.Loader(__file__, {"w": w, "share": method}, names=["w", "m", "v", "i"],
                                           weights={"w": ["m", "v"]})
                for i in loader.iterate(range(count)):
                    w = w + steps[i % 2]
                    loader.commit(w, m, v, i)
                loader.__exit__(None, None, None)
                rows.append(dict(kind="size", weights=size, method=str(method),
                                 **summary(first or second, choices, 101)))
                print(rows[-1], flush=True)
        blocks.Loader.settings = None
        for task, batch in (("digits", 128), ("text", 256)):
            tasks.STEPS[task] = 602
            args, *_ = tasks.load(task, 11)
            runs = {"original": cost.build(task, "analyze", root),
                    "2.0": cost.build(task, Settings(), root, "blocks")}
            for repeat in range(2):
                for method in (list(runs) if repeat % 2 else list(runs)[::-1]):
                    first.clear(), second.clear(), choices.clear()
                    blocks.Loader.settings = Settings(rule="error", every=100, batch=batch)
                    runs[method](*args)
                    rows.append(dict(kind=task, repeat=repeat, method=method, **summary(first or second, choices, 101)))
                    print(rows[-1], flush=True)
    out.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
