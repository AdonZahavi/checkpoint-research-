"""Small programs for the cases that are easy to get wrong. Run: python tests/test_pythia15.py

Every program is stopped right after each of its saves, started again with new arguments in a
newly loaded module, and compared with the original program.
"""
import os
import pickle
from pathlib import Path
import sys
import tempfile
import types

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pythia15 import persist                                            # noqa: E402
from pythia15.analysis import choose                                    # noqa: E402
from pythia15.transform import instrument, marked_line                  # noqa: E402

HEADER = "import time\nimport numpy as np\n\n\n"
VECTOR = lambda: (np.array([1.0, 2.0, 3.0]), 4)                         # noqa: E731

PROGRAMS = {
    # Problems found in Pythia 7105170 during the review of the follow-up study.
    "loop body ends in if/else": """
def run(x, n):
    a = np.zeros(3)
    b = np.zeros(3)
    for i in range(n):  # type: int
        if i % 2:
            a = a + x
        else:
            b = b + 2 * x
    return a, b
""",
    "value used only after the loop": """
def run(x, n):
    total = x * 0
    for i in range(n):  # type: int
        last = x * i
        total = total + last
    return total, last, i
""",
    "argument changed in place": """
def run(x, n):
    for i in range(n):  # type: int
        x += i
    return x
""",
    "argument given a new value": """
def run(x, n):
    for i in range(n):  # type: int
        x = x + i
    return x
""",
    "second name for an argument": """
def run(x, n):
    y = x
    for i in range(n):  # type: int
        y[0] += i
    return x, y
""",
    "two names for one list": """
def run(x, n):
    a = [0]
    b = a
    for i in range(n):  # type: int
        a = b
        a.append(i)
    b.append(100)
    return np.array(a), np.array(b)
""",
    "shared list changed only after the loop": """
def run(x, n):
    b = [0]
    for i in range(n):  # type: int
        a = b
    a.append(5)
    return np.array(a), np.array(b)
""",
    "name without a value at the first save": """
def run(x, n):
    for i in range(n):  # type: int
        if i == 1:
            seen = x * 2
        if i > 1:
            seen = seen + 1
    return seen
""",
    "no docstring, nested loops, continue": """
def run(x, n):
    s = x * 1.0
    for i in range(n):  # type: int
        if i == 2:
            continue
        for j in range(3):
            s[j] += i * j
    return s
""",
    "try, with and f-string": """
def run(x, *, n=4, limit=np.inf):
    s = 0.0
    names = []
    try:
        for i in range(n):  # type: int
            with np.errstate(divide="ignore"):
                s = s + float(np.sum(x / i))
            names.append(f"step {i}")
            if s > limit:
                break
        else:
            s = -s
    except ValueError as error:
        raise error
    return s, len(names)
""",
    "function that changes its argument": """
def push(target, x):
    view = target[1:]
    view += x[1:]

def run(x, n):
    s = np.zeros(3)
    for i in range(n):  # type: int
        push(s, x)
    return s
""",
    "changed through a view": """
def run(x, n):
    s = np.zeros((2, 3))
    row = s[0]
    for i in range(n):  # type: int
        s[0] += x
    return s
""",
    "random generator and start time": """
def run(x, n, rng):
    begin = time.time()
    s = x * 0
    for i in range(n):  # type: int
        s = s + rng.standard_normal(3)
    elapsed = time.time() - begin
    return s
""",
    "work array that is filled again": """
def run(x, n):
    work = np.zeros(3)
    s = x * 1.0
    for i in range(n):  # type: int
        np.multiply(s, 0.5, work)
        work += 1
        s = s + work
    return s
""",
    "locals()": """
def run(x, n):
    s = x * 0
    for i in range(n):  # type: int
        s = s + 1
        seen = float(locals()["s"][0])
    return s, seen
""",
    "closure": """
def run(x, n):
    s = [0.0]
    def add(v):
        s[0] += v
    for i in range(n):  # type: int
        add(i)
    return s[0]
""",
    # Problems found on the unseen libraries.
    "argument filled by an unknown function": """
def run(fill, x, n, out):
    for i in range(n):  # type: int
        fill(out, x * i)
    return i
""",
    "lambda as an argument": """
def run(f, x, n):
    for i in range(n):  # type: int
        x = f(x)
    return x
""",
    # Problems found on the rebuilt scikit-learn loops and on the calls of its tests.
    "wrongly declared as new": """
def new(f):
    return f
@new
def step(x):
    x += 1
    return x
def run(x, n):
    for i in range(n):  # type: int
        x = step(x)
    return x
""",
    "name set just before a break": """
def run(x, n):
    done = False
    for i in range(n):  # type: int
        x = x + 1
        if x[0] > 99:
            done = True
            break
    return x, done
""",
    "attribute and local name for one list": """
def run(model, n):
    model.parts = parts = []
    for i in range(n):  # type: int
        parts.append(i)
    parts.append(-1)
    return model.parts, len(parts)
""",
    "global random generator": """
def run(x, n):
    for i in range(n):  # type: int
        x = x + np.random.random_sample()
    return x
""",
    "one array inside another argument": """
def run(x, holder, n):
    for i in range(n):  # type: int
        x += 1
        holder.append(i)
    return holder[0]
""",
    "argument changed and then renamed": """
def run(x, n):
    for i in range(n):  # type: int
        x[0] += 1
        x = x * 2
    return x
""",
}
ARGUMENTS = {
    "try, with and f-string": lambda: (np.array([1.0, 2.0, 3.0]),),
    "random generator and start time": lambda: (np.ones(3), 4, np.random.RandomState(3)),
}
def counting():
    seen = []

    def f(v):
        seen.append(1)
        return v + len(seen)

    return f, np.ones(3), 4


ARGUMENTS["global random generator"] = lambda: np.random.seed(5) or VECTOR()
ARGUMENTS["attribute and local name for one list"] = lambda: (types.SimpleNamespace(), 4)
ARGUMENTS["function with its own state"] = counting


def held():
    x = np.array([1.0, 2.0])
    return x, [x], 4


ARGUMENTS["argument filled by an unknown function"] = lambda: (np.copyto, np.ones(3), 4, np.zeros(3))
ARGUMENTS["lambda as an argument"] = lambda: (lambda v: v * 2 + 1, np.ones(3), 4)
ARGUMENTS["one array inside another argument"] = held
SAVES = {   # exactly these names
    "work array that is filled again": ["s"],
    "changed through a view": ["s"],
    "random generator and start time": ["rng", "s"],
    "argument changed in place": ["x"],
    "name set just before a break": ["x"],
}
# A function that keeps its own count can't be saved. This is refused, not ignored.
COUNTING = """
def run(f, x, n):
    for i in range(n):  # type: int
        x = f(x)
    return x
"""
# Two saved names that are different views of one array: refused at the first save.
REFUSED = """
def run(x, n):
    s = np.zeros((2, 3))
    row = s[0]
    for i in range(n):  # type: int
        s[0] += x
        row[1] += 1
    return s, row
"""


class Stop(BaseException):
    pass


def module(code, path):
    path.write_text(code)
    loaded = types.ModuleType("program")
    loaded.__file__ = str(path)
    exec(compile(code, str(path), "exec"), vars(loaded))
    return loaded


def contents(arguments):
    return [pickle.dumps(a) for a in arguments if not callable(a)]


def same(a, b):
    a, b = (r if isinstance(r, tuple) else (r,) for r in (a, b))
    return len(a) == len(b) and all(np.asarray(x).tobytes() == np.asarray(y).tobytes() for x, y in zip(a, b))


def try_program(name, body, folder):
    source = HEADER + body.strip("\n") + "\n"
    arguments = ARGUMENTS.get(name, VECTOR)
    original = module(source, folder / "original.py")
    own = arguments()                       # the caller's objects, which run() may change
    expected = original.run(*own)
    expected_own = contents(own)
    line = marked_line(source, "run")
    choice = choose(source, vars(original), "run", line)
    save = choice.save
    code = instrument(source, "run", line, save, choice.changed, choice.last)
    commit = persist.Loader.commit
    own = arguments()
    assert same(module(code, folder / "saved.py").run(*own), expected), "normal run differs"
    assert contents(own) == expected_own, "normal run leaves different arguments"
    stop_after = 0
    while True:
        stop_after += 1

        def stopping(loader, values):
            commit(loader, values)
            if loader.saves == stop_after:
                raise Stop

        persist.Loader.commit = stopping
        try:
            module(code, folder / "saved.py").run(*arguments())
            return save, stop_after - 1
        except Stop:
            pass
        finally:
            persist.Loader.commit = commit
        assert list(folder.glob("*.pickle")), "no checkpoint"
        own = arguments()
        result = module(code, folder / "saved.py").run(*own)
        assert contents(own) == expected_own, f"the caller's arguments differ after save {stop_after}"
        assert same(result, expected), f"different after save {stop_after}, saved {save}"
        assert not list(folder.glob("*.pickle")), "the checkpoint was not used"


def main():
    failed = 0
    for name, body in PROGRAMS.items():
        with tempfile.TemporaryDirectory() as folder:
            os.environ["PYTHIA_CHECKPOINTS"] = folder
            try:
                save, saves = try_program(name, body, Path(folder))
                assert save == SAVES.get(name, save), f"saves {save}"
                assert saves >= 3, saves
                print("ok     ", name, save)
            except Exception as error:
                failed += 1
                print("FAILED ", name, type(error).__name__, error)
    for name, body in {"overlapping views": REFUSED, "function with its own state": COUNTING}.items():
        with tempfile.TemporaryDirectory() as folder:
            os.environ["PYTHIA_CHECKPOINTS"] = folder
            try:
                try_program(name, body, Path(folder))
                failed += 1
                print("FAILED ", name, "was not refused")
            except ValueError as error:
                print("ok      refused:", name, "-", error)
    sys.exit(f"{failed} failed" if failed else 0)


if __name__ == "__main__":
    main()
