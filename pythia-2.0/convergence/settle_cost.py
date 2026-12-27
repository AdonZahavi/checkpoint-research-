"""Seconds, bytes and extra memory per update for the rule without a minimum. Needs an idle machine."""
import contextlib
import json
import os
import statistics
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

import cost
import tasks
from pythia2 import blocks, persist as two
from pythia2.choose import Settings

BATCH = {"digits": 128, "text": 256}
UPDATES, REPEATS = 602, 3


def methods(task):
    """name: (settings or Pythia's mode, runtime, save every k-th update)"""
    error = dict(rule="error", every=100, batch=BATCH[task])
    return {"no checkpoints": (None, "persist", 1), "original Pythia": ("analyze", "persist", 1),
            **{f"original Pythia, every {k}": ("analyze", "persist", k) for k in (2, 3, 5, 10, 30)},
            "current 2.0": (Settings(every=100), "blocks", 1),
            **{f"no minimum, limit {n:g}": (Settings(limit=n, **error), "blocks", 1) for n in (1e-4, 1e-5, 1e-6)}}


def main(out, task, what):
    from checkpoint import persist as original

    out, rows, seen, skip = Path(out).resolve(), [], [], [1]
    base = original.Loader.commit

    def some(self, *values):
        """The original's own save, skipped on the other updates. The original code is not changed."""
        if (self.i + 1) % skip[0]:
            self.i += 1
        else:
            base(self, *values)
    original.Loader.commit = some
    for module in (original, two, blocks):
        def wrapped(self, *values, commit=module.Loader.commit):
            if what == "time":
                commit(self, *values)
                seen.append(time.perf_counter())
            else:
                before = tracemalloc.get_traced_memory()[0]
                tracemalloc.reset_peak()
                commit(self, *values)
                kept = sum(s.size for s in tracemalloc.take_snapshot().filter_traces(ours).statistics("filename"))
                seen.append((kept, tracemalloc.get_traced_memory()[1] - before))
        module.Loader.commit = wrapped
    ours = [tracemalloc.Filter(True, "*/pythia2/*"), tracemalloc.Filter(True, original.__file__)]
    tasks.STEPS[task] = UPDATES if what == "time" else 135
    args, *_ = tasks.load(task, 11)
    with tempfile.TemporaryDirectory() as root, contextlib.chdir(root), \
            contextlib.redirect_stderr(open(os.devnull, "w")):
        tempfile.tempdir = os.environ["PYTHIA2_DIR"] = root
        table = methods(task)
        runs = {name: cost.build(task, how, root, runtime) for name, (how, runtime, _) in table.items()}
        for repeat in range(REPEATS if what == "time" else 1):
            names = list(table)
            for name in names[3 * repeat:] + names[:3 * repeat]:
                how, _, skip[0] = table[name]
                two.Loader.settings = how if isinstance(how, Settings) else None
                seen.clear()
                start = time.perf_counter()
                if what == "memory":
                    if how is None:
                        continue
                    tracemalloc.start()
                runs[name](*args)
                if what == "memory":
                    tracemalloc.stop()
                    late = seen[70:-1]
                    rows.append(dict(task=task, method=name, usual=statistics.median(k + p for k, p in late),
                                     kept_most=max(k for k, _ in late), peak_most=max(p for _, p in late)))
                    continue
                # Without the first 100 updates, in which the probabilities are set often.
                each = (seen[-2] - seen[99]) / (len(seen) - 101) if seen else (time.perf_counter() - start) / UPDATES
                size = statistics.mean(two.Loader.last_written[100:-1]) if isinstance(how, Settings) else None
                rows.append(dict(task=task, method=name, seconds_per_update=each, bytes_per_update=size))
    out.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
