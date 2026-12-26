"""Seconds per update, disk use and restart time for different intervals. Needs an idle machine.

Each run is crashed at update 998, just before the longest interval would start a new file.
"""
import contextlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import cost
import tasks
from pythia2 import blocks, persist as two
from pythia2.choose import Settings
from tasks import load

CRASH, REPEATS = 998, 3
METHODS = {"original Pythia": "analyze", "exact every 3rd": Settings(rule="exact", every=3),
           "exact every 4th": Settings(rule="exact", every=4),
           **{f"weights, every {n}": Settings(every=n) for n in (10, 100, 1000)},
           **{f"blocks, every {n}": Settings(every=n) for n in (10, 1000)}}


class Crash(Exception):
    pass


def main(out, only):
    from checkpoint import persist as original

    rows = []
    out = Path(out).resolve()
    with contextlib.redirect_stderr(open(os.devnull, "w")):
        stamps, stop = [], [CRASH]
        for module in (original, two, blocks):
            commit = module.Loader.commit

            def timed(self, *values, commit=commit):
                commit(self, *values)
                stamps.append(time.perf_counter())
                if len(stamps) == stop[0]:
                    raise Crash
            module.Loader.commit = timed
        tasks.STEPS[only] = CRASH + 2
        args, *_ = load(only, 11)
        for repeat in range(REPEATS):
            names = list(METHODS)
            for name in names[repeat:] + names[:repeat]:
                with tempfile.TemporaryDirectory() as root, contextlib.chdir(root):
                    tempfile.tempdir = os.environ["PYTHIA2_DIR"] = root
                    how = METHODS[name]
                    two.Loader.settings = how if isinstance(how, Settings) else None
                    runtime = "blocks" if name.startswith("blocks") else "persist"
                    run = cost.build(only, how, root, runtime)
                    before = sum(f.stat().st_size for f in Path(root).rglob("*") if f.is_file())
                    stamps.clear()
                    stop[0] = CRASH
                    with contextlib.suppress(Crash):
                        run(*args)
                    each = (stamps[-1] - stamps[0]) / (CRASH - 1)
                    disk = sum(f.stat().st_size for f in Path(root).rglob("*") if f.is_file()) - before
                    # Until the first update after the restart is saved.
                    stamps.clear()
                    stop[0] = 1
                    start = time.perf_counter()
                    with contextlib.suppress(Crash):
                        run(*args)
                    rows.append(dict(task=only, method=name, seconds_per_update=each, disk_bytes=disk,
                                     restart_seconds=stamps[0] - start))
                    print(rows[-1], flush=True)
                tempfile.tempdir = None
    out.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
