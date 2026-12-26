"""Small programs for the cases that are easy to get wrong. Run: python tests/test_pythia15.py

Every program is stopped right after each of its saves, started again with new arguments in a
newly loaded module, and compared with the original program.
"""
import copy
import os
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
}
ARGUMENTS = {
    "try, with and f-string": lambda: (np.array([1.0, 2.0, 3.0]),),
    "random generator and start time": lambda: (np.ones(3), 4, np.random.RandomState(3)),
}
SAVES = {   # exactly these names
    "work array that is filled again": ["s"],
    "changed through a view": ["s"],
    "random generator and start time": ["rng", "s"],
    "argument changed in place": ["x"],
}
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


def same(a, b):
    a, b = (r if isinstance(r, tuple) else (r,) for r in (a, b))
    return len(a) == len(b) and all(np.asarray(x).tobytes() == np.asarray(y).tobytes() for x, y in zip(a, b))


def try_program(name, body, folder):
    source = HEADER + body.strip("\n") + "\n"
    arguments = ARGUMENTS.get(name, VECTOR)
    original = module(source, folder / "original.py")
    expected = original.run(*arguments())
    line = marked_line(source, "run")
    save = choose(source, vars(original), "run", line).save
    code = instrument(source, "run", line, save)
    commit = persist.Loader.commit
    assert same(module(code, folder / "saved.py").run(*arguments()), expected), "normal run differs"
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
        result = module(code, folder / "saved.py").run(*arguments())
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
    with tempfile.TemporaryDirectory() as folder:
        os.environ["PYTHIA_CHECKPOINTS"] = folder
        try:
            try_program("views", REFUSED, Path(folder))
            failed += 1
            print("FAILED  overlapping views were not refused")
        except ValueError as error:
            print("ok      overlapping views are refused:", error)
    sys.exit(f"{failed} failed" if failed else 0)


if __name__ == "__main__":
    main()
