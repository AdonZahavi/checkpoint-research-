"""Bytes the operating system really sends to the disk, which works in whole 4 KB pages (Linux only)."""
import contextlib
import os
import sys
import tempfile

import cost
import tasks
from pythia2 import persist as two
from pythia2.choose import Settings

UPDATES = 201


def sent():
    return int(dict(line.split(": ") for line in open("/proc/self/io"))["write_bytes"])


if __name__ == "__main__":
    for task in ("digits", "text"):
        tasks.STEPS[task] = UPDATES
        args, *_ = tasks.load(task, 11)
        for name in ("original Pythia", "probability", cost.BLOCKS):
            how = cost.METHODS[name]
            with tempfile.TemporaryDirectory() as root, contextlib.chdir(root), \
                    contextlib.redirect_stderr(open(os.devnull, "w")):
                tempfile.tempdir = os.environ["PYTHIA2_DIR"] = root
                run = cost.build(task, how, root, "blocks" if name == cost.BLOCKS else "persist")
                two.Loader.settings = how if isinstance(how, Settings) else None
                before = sent()
                run(*args)
                note = "" if name == "original Pythia" else f", requested {sum(two.Loader.last_written) / UPDATES / 1e6:.2f}"
                print(task, name, f"{(sent() - before) / UPDATES / 1e6:.2f} MB per update{note}", file=sys.stdout)
            tempfile.tempdir = None
