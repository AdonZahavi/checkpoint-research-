"""Seconds per update with checkpoints written to disk, and seconds to restart. Needs an idle machine."""
import contextlib
import importlib.util
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

from tasks import HERE, load, marks
import tasks
from instrument import generate_instrumented_file_text
from pythia2 import persist as two
from pythia2.choose import Settings
from pythia2.transform import instrument

UPDATES, REPEATS = 61, 5
METHODS = {"no checkpoints": None, "Locals": "naive", "original Pythia": "analyze",
           "probability": Settings(), "largest change": Settings(rule="drift", signal="window"),
           "everything, 2.0 format": Settings(rule="all"), "exact every 2nd": Settings(rule="exact", every=2)}


def build(task, how, folder):
    path = Path(folder) / f"{task}_{how if isinstance(how, str) else 'two' if how else 'none'}.py"
    source = HERE / (task + ".py")
    path.write_text(source.read_text() if how is None else instrument(source, marks(task))
                    if isinstance(how, Settings) else generate_instrumented_file_text(how, source, "run"))
    spec = importlib.util.spec_from_file_location("k", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.run


def main(out):
    from checkpoint import persist as original

    rows = []
    out = Path(out).resolve()
    with tempfile.TemporaryDirectory() as root, contextlib.chdir(root), \
            open(os.devnull, "w") as quiet, contextlib.redirect_stderr(quiet):
        tempfile.tempdir = os.environ["PYTHIA2_DIR"] = root
        # Time from the first to the last commit, so that start-up is not counted.
        stamps, sizes = [], []
        for module in (original, two):
            commit = module.Loader.commit

            def timed(self, *values, commit=commit):
                commit(self, *values)
                stamps.append(time.perf_counter())
            module.Loader.commit = timed
        for task in ("digits", "text"):
            tasks.STEPS[task] = UPDATES
            args, *_ = load(task, 11)
            runs = {name: build(task, how, root) for name, how in METHODS.items()}
            names = list(METHODS)
            for repeat in range(-1, REPEATS):
                turn = repeat % len(names)
                for name in names[turn:] + names[:turn]:
                    stamps.clear()
                    two.Loader.settings = METHODS[name] if isinstance(METHODS[name], Settings) else None
                    start = time.perf_counter()
                    runs[name](*args)
                    total = time.perf_counter() - start
                    # The last checkpoint is full for every rule, so it is left out.
                    each = (stamps[-2] - stamps[0]) / (UPDATES - 2) if stamps else total / UPDATES
                    if name in ("Locals", "original Pythia"):
                        log = next(Path("results").glob(f"*/{task}_{METHODS[name]}.tsv"))
                        sizes = [int(line.split()[1]) for line in log.read_text().splitlines()]
                    else:
                        sizes = two.Loader.last_written if stamps else [0, 0, 0]
                    if repeat >= 0:
                        rows.append(dict(task=task, method=name, seconds_per_update=each,
                                         bytes_per_update=statistics.mean(sizes[1:-1])))
    out.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
