"""Stops small training programs with a kill after several saves, starts them again and compares the results.

    python verification/repair-rounds/check.py [ROUND ...] [--only NAME ...] [--parts N --part K]

Every function of the round_*.py files that takes `x, y, steps, rate, batch, seed` is one program. The loop with the
checkpoints is the first one with the comment `# saved here`, or else the first one with `for step in`, or else the first one that is not inside another statement. `make_NAME`
makes the other arguments. A program is written as "refused" if Pythia 1.5 stops it with an error, which is not a wrong result.
"""
import argparse
import importlib
import inspect
import os
from pathlib import Path
import pickle
import random
import shutil
import sys
import tempfile
import warnings

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[1] / "pythia-1.5")]
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
warnings.simplefilter("ignore")

import numpy as np

import loop_test
from pythia15 import persist, transform


def data():
    generator = np.random.default_rng(5)
    x = generator.normal(size=(48, 12))
    return x, (x[:, 0] + generator.normal(size=48) > 0).astype(float)


def programs(module):
    """name -> function or method with the loop, and the line of the loop"""
    found = {}
    where = getattr(module, "WHERE", {})      # the loop may be in a method or another function that the program calls
    for name, function in vars(module).items():
        if inspect.isfunction(function) and function.__module__ == module.__name__:
            if [*inspect.signature(function).parameters][:6] == "x y steps rate batch seed".split():
                place = where.get(name, name)
                for part in place.split("."):
                    function = vars(function if "." in place and part != place.split(".")[0] else module)[part]
                lines, first = inspect.getsourcelines(function)
                loops = [k for k, line in enumerate(lines) if line.startswith("    " * place.count(".") + "    for ")]
                steps = [k for k in loops if lines[k].lstrip().startswith("for step in")]
                steps = [k for k, line in enumerate(lines) if "# saved here" in line] or steps
                if loops:
                    found[name] = place, first + (steps or loops)[0]
    return found


def run(module, name):
    np.random.seed(3)
    random.seed(3)
    x, y = data()
    make = getattr(module, "make_" + name, None)
    return getattr(module, name)(x, y, 12, 0.6, 8, 3, *(make(x, y, 3) if make else ()))


def child(work):
    """The result of `work` in a new process, or None if that process was killed."""
    read, write = os.pipe()
    pid = os.fork()
    if not pid:
        os.close(read)
        sys.stdout = open(os.devnull, "w")
        try:
            out = pickle.dumps(work())
        except BaseException as error:
            out = pickle.dumps(("ERROR", f"{type(error).__name__}: {str(error)[:150]}"))
        with os.fdopen(write, "wb") as file:
            file.write(out)
        os._exit(0)
    os.close(write)
    with os.fdopen(read, "rb") as file:
        out = file.read()
    os.waitpid(pid, 0)
    return pickle.loads(out) if out else None


def job(module, name, loop, folder, kill_after=0):
    """Run a program, with checkpoints if there is a folder for them."""
    def work():
        info = {"saves": 0, "bytes": 0, "resumed": False}
        if folder:
            os.makedirs(folder, exist_ok=True)
            os.environ["PYTHIA_CHECKPOINTS"] = folder
            transform.checkpoint(module.__name__, *loop, folder=folder)
            commit, start = persist.Loader.commit, persist.Loader.__init__

            def counted(self, values):
                commit(self, values)
                info["saves"] += 1
                info["bytes"] += self.last_size
                if info["saves"] == kill_after:
                    os._exit(0)

            def started(self, *arguments, **named):
                start(self, *arguments, **named)
                info["resumed"] |= bool(self.saves)

            persist.Loader.commit, persist.Loader.__init__ = counted, started
        return loop_test.leaves(run(module, name)), info
    return child(work)


def check(module, name, loop):
    folder = tempfile.mkdtemp(dir="/dev/shm" if os.path.isdir("/dev/shm") else None)
    try:
        right, full = job(module, name, loop, None), job(module, name, loop, os.path.join(folder, "0"))
        if right[0] == "ERROR":
            return "the program itself fails", right[1]
        if full[0] == "ERROR":
            return "refused", full[1]
        saves, wrong = full[1]["saves"], [] if full[0] == right[0] else ["without a crash"]
        for k in sorted(k for k in {1, 2, 3, saves // 2, saves - 1, saves} if 0 < k <= saves):
            place = os.path.join(folder, str(k))
            job(module, name, loop, place, k)
            again = job(module, name, loop, place)
            if again[0] != right[0] or not again[1]["resumed"]:
                wrong.append(f"after save {k}" + (": " + again[1] if again[0] == "ERROR" else ""))
        return "WRONG" if wrong else "right", "; ".join(wrong) or f"{full[1]['bytes'] // max(saves, 1)} bytes per save"
    finally:
        shutil.rmtree(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("rounds", nargs="*")
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--part", type=int, default=0)
    options = parser.parse_args()
    todo = []
    for file in sorted(HERE.glob("round_*.py")):
        if not options.rounds or file.stem[-2:] in [r.zfill(2) for r in options.rounds]:
            module = importlib.import_module(file.stem)
            todo += [(module, name, loop) for name, loop in programs(module).items() if not options.only or name in options.only]
    count = {}
    for module, name, loop in todo[options.part::options.parts]:
        verdict, detail = check(module, name, loop)
        count[verdict] = count.get(verdict, 0) + 1
        print(f"{module.__name__}  {name:28} {verdict:8} {detail}", flush=True)
    print(count)
