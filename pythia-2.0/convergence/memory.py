"""Extra memory of each method while the program trains: kept between checkpoints, and at the peak of one."""
import contextlib
import json
import os
import sys
import tempfile
import tracemalloc
from pathlib import Path

import cost
import tasks
from pythia2 import blocks, persist as two
from pythia2.choose import Settings
from tasks import load

UPDATES = 25


def main(out):
    from checkpoint import persist as original

    rows, seen = [], []
    out = Path(out).resolve()
    with tempfile.TemporaryDirectory() as root, contextlib.chdir(root), \
            contextlib.redirect_stderr(open(os.devnull, "w")):
        tempfile.tempdir = os.environ["PYTHIA2_DIR"] = root
        for module in (original, two, blocks):
            commit = module.Loader.commit

            def traced(self, *values, commit=commit):
                before = tracemalloc.get_traced_memory()[0]
                tracemalloc.reset_peak()
                commit(self, *values)
                kept = sum(s.size for s in tracemalloc.take_snapshot().filter_traces(ours).statistics("filename"))
                seen.append((kept, tracemalloc.get_traced_memory()[1] - before))
            module.Loader.commit = traced
        ours = [tracemalloc.Filter(True, "*/pythia2/*"), tracemalloc.Filter(True, original.__file__)]
        for task in ("digits", "text"):
            tasks.STEPS[task] = UPDATES
            args, *_ = load(task, 11)
            for name, how in cost.METHODS.items():
                if how is None:
                    continue
                run = cost.build(task, how, root, "blocks" if name == cost.BLOCKS else "persist")
                two.Loader.settings = how if isinstance(how, Settings) else None
                seen.clear()
                tracemalloc.start()
                run(*args)
                tracemalloc.stop()
                middle = seen[1:-1]
                rows.append(dict(task=task, method=name, kept_mean=sum(k for k, _ in middle) / len(middle),
                                 kept_most=max(k for k, _ in middle), kept_usual=sorted(k for k, _ in middle)[len(middle) // 2],
                                 peak_usual=sorted(p for _, p in middle)[len(middle) // 2], peak_most=max(p for _, p in middle)))
    out.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
