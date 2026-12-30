"""Fix 3 on programs whose variables share memory with the inputs or with each other.

    python sharing.py ORIGINAL [--out FILE]

Every program is stopped after every save, restarted, and compared with a run that was never stopped. The restart
is also stopped after every save and restarted again. What the caller sees in the inputs is compared too.
Versions: the original, fixes 1 and 2, all fixes.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

VERSIONS = {"original": ("original", ""), "fixes 1+2": ("fixed", "1,2"), "fixes 1+2+3": ("fixed", "1,2,3")}
BRANCH = """
{before}
    t = 0
    for i in range(4):  # type: int
        if i == {when}:
            {then}
        else:
            t = t + i
{other}
    {after}
    return {result}
"""
A = "x: np.ndarray, y: np.ndarray", "float"
L = "x: list[int], y: list[int]", "int"
N = "x: list[list[int]], y: list[int]", "int"
D = "x: dict[str, list[int]], y: list[int]", "int"
B = "    b = np.zeros(4)"


def branch(kind, before, then, after="x[0] = 7", result="b[0] + 10 * b[1] + t", other="", when=1):
    return kind, BRANCH.format(before=before, then=then, after=after, result=result, when=when,
                               other=f"            {other}" if other else "")


PROGRAMS = {
    "input": branch(A, B, "b = x"),
    "input, at the first update": branch(A, "    b = x", "b = x", when=0),
    "input, at the last update": branch(A, B, "b = x", when=3),
    "slice [:]": branch(A, B, "b = x[:]"),
    "slice [1:]": branch(A, B, "b = x[1:]", "x[1] = 7"),
    "slice [:2]": branch(A, B, "b = x[:2]"),
    "slice of a slice": branch(A, B, "b = x[1:][1:]", "x[2] = 7"),
    "slice, written through b": branch(A, B, "b = x[1:]", "b[0] = 7", "x[1] + 10 * b[1] + t"),
    "slice before the loop": branch(A, "    v = x[1:]\n" + B, "b = v", "x[1] = 7"),
    "input or input": branch(A, "    b = y", "b = x", "x[0] = 7\n    y[0] = 8"),
    "local array": branch(A, "    a = np.zeros(4)\n" + B, "b = a", "a[0] = 7"),
    "slice of a local array": branch(A, "    a = np.zeros(4)\n" + B, "b = a[1:]", "a[1] = 7"),
    "content changed in a branch": branch(A, "    b = np.zeros(4)\n    c = b", "b[1] = 5", "c[0] = 7"),
    "slice changed in a branch": branch(A, "    a = np.zeros(4)\n    b = a[1:]", "b[1] = 5", "a[1] = 7"),
    "whole content changed": branch(A, "    b = np.zeros(4)\n    c = b", "b[:] = x", "c[0] = 7"),
    "input changed, second name": branch(A, B, "b = x", other="x[1] = i"),
    "input changed through b": branch(A, "    b = x", "b[1] = 5", "x[0] = 7"),
    "best = input weights": branch(A, "    w = np.zeros(4)\n    b = y", "b = w", "y[0] = 7", other="w = w + x"),
    "two names, new array": branch(A, B + "\n    c = np.zeros(4)", "b = x + y\n            c = b", "c[0] = 7"),
    "list": branch(L, "    b = [1, 2]", "b = x"),
    "list, content changed": branch(L, "    b = [1, 2]\n    c = b", "b[1] = 5", "c[0] = 7"),
    "list, append": branch(L, "    b = [1, 2]\n    c = b", "b.append(5)", "c[0] = 7", "b[0] + 10 * b[-1] + t"),
    "list item": branch(N, "    b = [1, 2]", "b = x[1]", "y[0] = 7", "b[0] + t"),
    "list item, written later": branch(N, "    b = [1, 2]\n    c = x[1]", "b = c", "c[0] = 7"),
    "list with an input": branch(L, "    b = [y]", "b = [x]", "x[0] = 7", "b[0][0] + t"),
    "input inside a dict": branch(D, "    b = [1, 2]", 'b = x["k"]', "y[0] = 7", "b[0] + t"),
    "dict": branch(D, "    b = {'k': [0, 0]}", "b = x", "y[0] = 7", 'b["k"][0] + t'),
    "input or new array": branch(A, B, "b = x", other="b = x + i"),
    "new array or input": branch(A, B, "b = x + i", other="b = x"),
    "input name gets a new array": branch(A, B, "b = x\n            x = y", "y[0] = 7\n    b[1] = 5", "x[0] + 10 * b[1] + 100 * b[0] + t"),
    "input name gets a new array before the loop": branch(A, "    x = y + 1\n" + B, "b = x"),
    "input, then new array": branch(A, B, "b = x\n        elif i == 2:\n            b = x + i"),
    "new array, then input": branch(A, B, "b = x + i\n        elif i == 2:\n            b = x"),
    "input name gets another input": branch(A, "    x = y\n" + B, "b = x", "y[0] = 7"),
    "input changed before every crash": branch(A, B, "b = x[1:]", "x[1] = x[1] + 7", other="x[1] = x[1] + i"),
    "input list changed before every crash": branch(L, "    b = [1, 2]", "b = x", "x[1] = x[1] + 7", other="x[1] = x[1] + i"),
    "continue": (A, """
    b = np.zeros(4)
    t = 0
    for i in range(4):  # type: int
        if i == 1:
            b = x[1:]
            continue
        t = t + i
    x[1] = 7
    return b[0] + t
"""),
    "nested, second name of an input": (A, """
    t = 0
    for k in range(2):
        b = x
        for i in range(3):  # type: int
            x[0] = i + 7
            t = (t * 3 + b[0]) % 1009
            b = x
    return t
"""),
    "nested, second name of an input, list": (L, """
    t = 0
    for k in range(2):
        b = x
        for i in range(3):  # type: int
            x[0] = i + 7
            t = (t * 3 + b[0]) % 1009
            b = x
    return t
"""),
    "nested, second name of a local array": (A, """
    t = 0
    a = np.zeros(4)
    for k in range(2):
        b = a
        for i in range(3):  # type: int
            a[0] = i + 7
            t = (t * 3 + b[0]) % 1009
            b = a
    return t
"""),
    "nested": (A, """
    b = np.zeros(4)
    t = 0
    for k in range(2):
        for i in range(3):  # type: int
            if i == k:
                b = x[k:]
            else:
                t = t + i
        x[k] = 7 + k
        t = t + b[0]
    return b[0] + t
"""),
}


def text(kind, body):
    parameters, result = kind
    return f"import numpy as np\n\n\ndef run({parameters}) -> {result}:\n    \"\"\"Sharing.\"\"\"{body}"


def inputs(kind):
    import numpy as np
    if kind == A:
        return np.array([1., 2, 3, 4]), np.array([5., 6, 7, 8])
    if kind == D:
        inner = [1, 2]
        return {"k": inner}, inner
    if kind == N:
        inner = [3, 4]
        return [[1, 2], inner], inner
    return [1, 2], [3, 4]


class Stop(BaseException):
    pass


def worker(root):
    sys.path.insert(0, root)
    os.chdir(root)
    sys.modules["checkpoint.homegrown_snapshot"] = type(sys)("none")
    sys.modules["checkpoint.homegrown_snapshot"].make_snapshotter = lambda step: None
    sys.stderr = open(os.devnull, "w")
    from pythia.analysis import analyze_and_transform
    from checkpoint import persist
    report, state = {}, {}
    commit, write = persist.Loader.commit, persist.atomic_write_file

    def counted(loader, *values):
        commit(loader, *values)
        state["calls"] += 1
        if state["calls"] == state["stop"]:
            raise Stop

    def written(name, data):
        state["bytes"] += len(data)
        write(name, data)

    persist.Loader.commit, persist.atomic_write_file = counted, written
    persist.compute_hash = lambda file, *env: str(state["key"](env))      # addresses differ inside one process
    sys.stderr = open(os.devnull, "w")
    with tempfile.TemporaryDirectory() as root:
        os.chdir(root)
        for name, (kind, body) in PROGRAMS.items():
            file = Path(root) / "program.py"
            file.write_text(text(kind, body))
            space, record = {}, {"wrong": [], "wrong after two stops": 0, "pairs": 0}
            exec(text(kind, body), space)

            def call(run):
                arguments = inputs(kind)
                result = float(run(*arguments))
                return repr((result, arguments))

            expected = call(space["run"])
            try:
                here = os.getcwd()
                os.chdir(sys.path[0])
                code = analyze_and_transform(file, "run", simplify=False)
            except Exception as error:
                report[name] = {"refused": f"{type(error).__name__}: {error}"[:90]}
                continue
            finally:
                os.chdir(here)

            def attempt(folder, stop=0):
                """True: right, False: wrong, None: stopped."""
                state.update(calls=0, stop=stop, bytes=0, key=lambda env: hashlib.md5(re.sub("0x[0-9a-f]+", "", repr(env)).encode()).hexdigest())
                tempfile.tempdir = folder
                space = {"__file__": str(file)}
                exec(code, space)
                try:
                    return call(space["run"]) == expected
                except Stop:
                    return None
                except Exception:
                    return False
                finally:
                    tempfile.tempdir = None

            whole = attempt(tempfile.mkdtemp(dir=root))
            record.update(code=[s.strip() for s in code.splitlines() if "commit(" in s], bytes=state["bytes"], whole=whole)
            for k in range(1, state["calls"] + 1):
                folder = tempfile.mkdtemp(dir=root)
                attempt(folder, k)
                if not attempt(folder):
                    record["wrong"].append(k)
                for j in range(1, state["calls"] + 1):
                    folder = tempfile.mkdtemp(dir=root)
                    attempt(folder, k)
                    if attempt(folder, j) is None:
                        record["pairs"] += 1
                        record["wrong after two stops"] += not attempt(folder)
            report[name] = record
        os.chdir("/")
    print(json.dumps(report))


def main():
    if sys.argv[1] == "--worker":
        return worker(sys.argv[2])
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("original", type=Path)
    parser.add_argument("--out", type=Path)
    options = parser.parse_args()
    roots = {"original": options.original.resolve(), "fixed": Path(__file__).resolve().parents[1] / "pythia-fixed"}
    running = {version: subprocess.Popen([sys.executable, "-W", "ignore", __file__, "--worker", str(roots[copy_])],
                                         env=os.environ | {"PYTHIA_FIXES": fixes}, stdout=subprocess.PIPE, text=True)
               for version, (copy_, fixes) in VERSIONS.items()}
    reports = {version: json.loads(process.communicate()[0]) for version, process in running.items()}
    print("program | " + " | ".join(f"{v}: wrong after stop, after two stops, bytes" for v in VERSIONS))
    for name in PROGRAMS:
        cells = [r[name].get("refused") or f"{r[name]['wrong'] or '-'}{'' if r[name]['whole'] else ' WRONG WITHOUT STOP'}, "
                 f"{r[name]['wrong after two stops']}/{r[name]['pairs']}, {r[name]['bytes']}" for r in reports.values()]
        print(name, "|", " | ".join(cells))
    if options.out:
        options.out.write_text(json.dumps(reports, indent=1) + "\n")


if __name__ == "__main__":
    main()
