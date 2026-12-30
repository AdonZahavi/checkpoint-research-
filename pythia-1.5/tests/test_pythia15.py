"""Small programs for the cases that are easy to get wrong. Run: python tests/test_pythia15.py

Every program is stopped right after each of its saves, started again with new arguments in a
newly loaded module, and compared with the original program.
"""
import functools
import io
import itertools
import os
import pickle
from pathlib import Path
import sys
import tempfile
import time
import types

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pythia15 import persist                                            # noqa: E402
from pythia15.analysis import choose                                    # noqa: E402
from pythia15.transform import instrument, marked_line                  # noqa: E402

HEADER = "import collections\nimport time\nimport types\nimport numpy as np\n\n\n"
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
    "neighbours that point to each other": """
def run(node, n):
    made = []
    for i in range(n):  # type: int
        made.append(types.SimpleNamespace(value=i, neighbour=node.neighbour))
    node.neighbour.made = made
    return [m.neighbour is node.neighbour for m in made]
""",
    "second view of an argument": """
def run(x, n):
    y = x[::-1]
    for i in range(n):  # type: int
        y[0] += 1
        x[0] += y[1]
    return y
""",
    "function with its own state": """
def run(f, x, n):
    for i in range(n):  # type: int
        x = f(x)
    return x
""",
    "overlapping views": """
def run(x, n):
    s = np.zeros((2, 3))
    row = s[0]
    for i in range(n):  # type: int
        s = s + x
        row = s[0]
        row += 1
    s[0, 1] = 100
    return s, row
""",
    "views inside an object": """
def run(node, n):
    for i in range(n):  # type: int
        node.room = np.zeros(5)
        node.used = node.room[:i + 1]
        node.used += i
    node.room[0] = 7
    return node.used, node.room
""",
    "tree with links in both directions": """
def run(node, n):
    for i in range(n):  # type: int
        child = types.SimpleNamespace(parent=node, value=i, before=node.last)
        node.children.append(child)
        node.last.value += 1
        node.last = child
    return [c.parent is node for c in node.children] + [c.before.value for c in node.children]
""",
    "compiled object that changes inside another one": """
def run(node, n):
    for i in range(n):  # type: int
        next(node.numbers)
        node.sum += next(node.numbers)
    return node.sum
""",
    "array filled only later": """
def run(x, n):
    s = np.empty(4)
    s[:] = time.perf_counter()
    for i in range(2 * n):  # type: int
        if i >= n:
            s[i - n] = i
    return s
""",
    "file in memory": """
def run(file, n):
    s = 0
    for i in range(n):  # type: int
        s += len(file.readline())
        if i == n - 1:
            return s, file.tell()
""",
    "other kinds of dict": """
def run(x, n):
    count, order, groups = collections.Counter(), collections.OrderedDict(), collections.defaultdict(list)
    for i in range(n):  # type: int
        count[i % 3] += 2
        order[-i] = i
        order.move_to_end(0)
        groups[i % 2].append(i)
    return sorted(count.items()), list(order.items()), [groups[0], groups[1]] == [[0, 2], [1, 3]]
""",
    "compiled objects that hold each other": """
def run(node, n):
    for i in range(n):  # type: int
        node.sum += node.first(i) + node.second(1)
    return node.sum
""",
    "import inside the function": """
def run(x, n):
    import math
    for i in range(n):  # type: int
        x = x + math.sqrt(i)
        m = math
    return x, m is math
""",
    "argument without contents yet": """
def run(out, x, n):
    out[:] = x
    for i in range(n):  # type: int
        out += i
    return out.sum()
""",
    "view of an array made before the loop": """
def run(x, n):
    s = np.zeros((2, 3))
    row = s[0]
    for i in range(n):  # type: int
        s[0] += x
        row[1] += 1
    return s, row
""",
    "array with arbitrary contents before the loop": """
def run(x, n):
    s = np.empty(4)
    s[:] = time.perf_counter()
    for i in range(2 * n):  # type: int
        s[i // 2] = i
    return s
""",
    "set of names": """
def run(names, n):
    s = ""
    for i in range(n):  # type: int
        s = s + str(i)
    return s, len(names)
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


ARGUMENTS["neighbours that point to each other"] = lambda: (types.SimpleNamespace(neighbour=types.SimpleNamespace()), 4)
ARGUMENTS["file in memory"] = lambda: (io.StringIO("a\nbbb\ncc\nd\neeeeee"), 4)
ARGUMENTS["views inside an object"] = ARGUMENTS["neighbours that point to each other"]
ARGUMENTS["tree with links in both directions"] = lambda: (
    types.SimpleNamespace(children=[], last=types.SimpleNamespace(value=5)), 4)
ARGUMENTS["compiled object that changes inside another one"] = lambda: (
    types.SimpleNamespace(numbers=itertools.count(3), sum=0), 4)
ARGUMENTS["set of names"] = lambda: ({"one", "two", "three", "four"}, 4)
ARGUMENTS["global random generator"] = lambda: np.random.seed(5) or VECTOR()
ARGUMENTS["attribute and local name for one list"] = lambda: (types.SimpleNamespace(), 4)
ARGUMENTS["function with its own state"] = counting


def numbering():
    count = 0

    def f(v):
        nonlocal count
        count += 1
        return v + count

    return f, np.ones(3), 4


ARGUMENTS["function with its own number"] = numbering


ARGUMENTS["argument without contents yet"] = lambda: (np.full(3, time.perf_counter()), np.ones(3), 4)


def cycle():
    """Two objects with compiled parts that point to each other."""
    first, second = functools.partial(max, 2), functools.partial(max, 3)
    first.other, second.other = second, first
    first.itself = [first]
    return types.SimpleNamespace(first=first, second=second, sum=0), 4


ARGUMENTS["compiled objects that hold each other"] = cycle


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
# These are refused, not ignored.
REFUSED = {
    "function with its own number": """
def run(f, x, n):
    for i in range(n):  # type: int
        x = f(x)
    return x
""",
    "arrays on one buffer that is not an array": """
def run(x, n):
    for i in range(n):  # type: int
        memory = bytearray(24)
        s = np.frombuffer(memory)
        row = np.frombuffer(memory)
        s[0] = i
    return s, row
""",
    "generator": """
def run(x, n):
    parts = (i for i in range(100))
    for i in range(n):  # type: int
        x = x + next(parts)
    return x
""",
}



class Stop(BaseException):
    pass


def module(code, path):
    path.write_text(code)
    loaded = types.ModuleType("program")
    loaded.__file__ = str(path)
    exec(compile(code, str(path), "exec"), vars(loaded))
    return loaded


def contents(arguments):
    return [pickle.dumps(a) for a in arguments if not callable(a) and not isinstance(a, io.IOBase)]


def same(a, b):
    a, b = (r if isinstance(r, tuple) else (r,) for r in (a, b))
    return len(a) == len(b) and all(np.asarray(x).tobytes() == np.asarray(y).tobytes() for x, y in zip(a, b))


def try_program(name, body, folder, version="static"):
    source = HEADER + body.strip("\n") + "\n"
    arguments = ARGUMENTS.get(name, VECTOR)
    original = module(source, folder / "original.py")
    own = arguments()                       # the caller's objects, which run() may change
    expected = original.run(*own)
    expected_own = contents(own)
    line = marked_line(source, "run")
    choice = choose(source, vars(original), "run", line)
    save = choice.save
    code = instrument(source, "run", line, save, choice.changed, choice.last, version)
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


def check_decided_before(folder):
    """What is written does not depend on what happens in the loop. `x` may change, and changes once."""
    source = HEADER + """
def run(x, y, n):
    for i in range(n):  # type: int
        if i == 3:
            x[0] += y[0]
    return x
"""
    choice = choose(source, vars(module(source, folder / "original.py")), "run", marked_line(source, "run"))
    code = instrument(source, "run", marked_line(source, "run"), choice.save, choice.changed, choice.last)
    commit, sizes = persist.Loader.commit, []

    def noted(loader, values):
        commit(loader, values)
        sizes.append(loader.last_size)

    persist.Loader.commit = noted
    try:
        module(code, folder / "saved.py").run(np.arange(500.0), np.ones(700), 8)
    finally:
        persist.Loader.commit = commit
    assert len(sizes) == 8 and len(set(sizes)) == 1 and 4000 < sizes[0] < 5000, sizes


def main():
    failed = 0
    with tempfile.TemporaryDirectory() as folder:
        os.environ["PYTHIA_CHECKPOINTS"] = folder
        try:
            check_decided_before(Path(folder))
            print("ok      the same objects are written after every update")
        except Exception as error:
            failed += 1
            print("FAILED  the same objects are written after every update", type(error).__name__, error)
    for version in ("static", "inputs"):
        for name, body in PROGRAMS.items():
            with tempfile.TemporaryDirectory() as folder:
                os.environ["PYTHIA_CHECKPOINTS"] = folder
                try:
                    save, saves = try_program(name, body, Path(folder), version)
                    assert save == SAVES.get(name, save), f"saves {save}"
                    assert saves >= 3, saves
                    print("ok     ", version, name, save)
                except Exception as error:
                    failed += 1
                    print("FAILED ", version, name, type(error).__name__, error)
        for name, body in REFUSED.items():
            with tempfile.TemporaryDirectory() as folder:
                os.environ["PYTHIA_CHECKPOINTS"] = folder
                try:
                    try_program(name, body, Path(folder), version)
                    failed += 1
                    print("FAILED ", version, name, "was not refused")
                except (ValueError, TypeError) as error:
                    print("ok      refused:", version, name, "-", error)
    sys.exit(f"{failed} failed" if failed else 0)


if __name__ == "__main__":
    main()
