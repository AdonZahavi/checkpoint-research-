"""Compare the original Pythia with the fixed copy: crashes, saved variables, bytes and time.

    python check.py crashes ORIGINAL [--rebuilt FOLDER] [--out FILE]
    python check.py times   ORIGINAL [--rebuilt FOLDER] [--out FILE]

ORIGINAL is an unchanged copy of Pythia, revision 7105170. FOLDER holds sklearn-rebuilt and
outside-loops (pull request 2); without it the 16 rebuilt scikit-learn loops are left out.

`crashes`: a process is killed (SIGKILL) right after update k has finished its call of `commit`, a
new process runs the same call, and the result must equal the original program's, byte for byte. All
k up to 8 are used, then the middle one and the last two. After the last update this is the moment
between the last save and the end of the loop.
`times`: one run at a time, the versions take turns. Checkpoints go to /dev/shm, so the speed
of a disk plays no part.
"""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import pickle
import random
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import types

# One thread: with more, scikit-learn's K-means adds numbers in another order in every run.
os.environ |= {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
HERE = Path(__file__).resolve().parent
REPO = HERE.parent
# version: (which copy of Pythia, PYTHIA_FIXES). "locals" is the original's simple baseline.
VERSIONS = {"original": ("original", ""), "locals": ("original", ""), "fixes off": ("fixed", ""),
            "fix 1": ("fixed", "1"), "fix 2": ("fixed", "2"), "fix 3": ("fixed", "3"),
            "fixes 1+2": ("fixed", "1,2"), "fixed": ("fixed", "1,2,3")}
STEPS = {"forest": 20, "gmm": 15, "mlp": 35, "tree": 127, "tree_routed": 127, "bayes": 32,
         "logistic": 35, "poly": 35, "als": 15, "hmm": 15, "lora": 35, "dqn": 300}
SEED = 11


# ---- the programs: name -> (group, source file, function, arguments) ----

def small_programs():
    from collections import OrderedDict
    import numpy as np
    from scipy.special import expit
    old, new = REPO / "pythia-fixes" / "tests", HERE / "programs"
    three = np.array([1.0, 2.0, 3.0])

    def training(seed):
        rng = np.random.default_rng(seed)
        x, xv = rng.normal(size=(48, 12)), rng.normal(size=(64, 12))
        true = np.where(np.arange(12) < 3, 1.0, 0.0)
        y, yv = ((rng.random(len(m)) < expit(1.5 * m @ true)).astype(float) for m in (x, xv))
        return x, y, xv, yv, 60, 0.6, 8, 4

    x, y = training(SEED)[:2]
    programs = {
        "exit_value": ("case 1", old / "exit_value.py", (three, 4)),
        "exit_value, one update": ("case 1", old / "exit_value.py", (three, 1)),
        "list_items": ("case 1", new / "list_items.py", ([3, 1, 4, 1, 5],)),
        "nested_number": ("case 2", new / "nested_number.py", (2, 4)),
        "nested_momentum": ("case 2", new / "nested_momentum.py", (x, y, 3, 6)),
        "branch_write": ("case 3", old / "branch_write.py", (4,)),
        "branch_continue": ("case 3", new / "branch_continue.py", (4,)),
        **{f"early_stopping, seed {s}": ("case 3", new / "early_stopping.py", training(s)) for s in (11, 29, 47)},
        "branch_shared": ("care", new / "branch_shared.py", (4,)),
        "unbound_if": ("care", old / "unbound_if.py", (three, 4)),
        "unbound_else": ("care", old / "unbound_else.py", (three, 4)),
        "shared_array": ("care", old / "shared_array.py", (4,)),
        "shared_list": ("care", old / "shared_list.py", (4,)),
        "rebind_view": ("care", old / "rebind_view.py", (4,)),
        "param_alias": ("care", old / "param_alias.py", (three, 4)),
        "view_write": ("limit", old / "view_write.py", (4,)),
        "view_in_loop": ("limit", old / "view_in_loop.py", (4,)),
        "param_write": ("limit", old / "param_write.py", (three, 4)),
        "loop_ends_branch": ("limit", new / "loop_ends_branch.py", (4,)),
        "single_end_param": ("limit", new / "single_end_param.py", (three, 4)),
        "branch_param": ("care", new / "branch_param.py", (three, 4)),
        "swap_in_nested_loop": ("care", new / "swap_in_nested_loop.py", (4,)),
        "swap_in_branch": ("care", new / "swap_in_branch.py", (6,)),
        "every_second_row_input": ("care", new / "every_second_row_input.py", (np.zeros((6, 8))[::2], 4, 3)),
        "dict_keys_in_nested_loop": ("care", new / "dict_keys_in_nested_loop.py", (3,)),
        "dict_keys_in_branch": ("care", new / "dict_keys_in_branch.py", (6,)),
        "object_slice": ("care", new / "object_slice.py", (np.array([1, 2, 3], dtype=object), 3)),
        "work_array": ("care", new / "work_array.py", (4, 1000)),
        "work_array_not_nested": ("care", new / "work_array_not_nested.py", (4, 1000)),
        "work_array_needed": ("case 2", new / "work_array_needed.py", (4, 1000)),
        "masked_array_input": ("care", new / "masked_array_input.py", (np.ma.masked_array(np.zeros((6, 8))), 4)),
        "one_of_two": ("care", new / "one_of_two.py", (OrderedDict({2: 0}), OrderedDict({1: 0}), 4)),
        "nested_param": ("care", new / "nested_param.py", (three, 3)),
    }
    return {name: (group, path, "run", args) for name, (group, path, args) in programs.items()}


def paper_programs(original):
    import numpy as np
    rng = np.random.default_rng(3)
    centers = rng.normal(size=(5, 2)) * 3
    points = centers[rng.integers(0, 5, 1000)] + rng.normal(size=(1000, 2)) * 1.8
    features = rng.normal(size=(60, 12))
    target = features[:, [1, 4, 7]] @ [3.0, -2.0, 1.0] + 5
    numbers, graph = random.Random(3), {k: set() for k in range(12)}
    for a in range(12):
        for b in range(a):
            if numbers.random() < 0.5 or b == 0:
                graph[a].add(b)
                graph[b].add(a)
    found = {"K-means, stops by itself": ("k_means", (points, 5, 1000)),
             "K-means, uses all 6 updates": ("k_means", (points, 5, 6)),
             "OMP": ("omp", (features, target, 6)), "Pivoter": ("pivoter", (graph, 0)), "Noploop": ("trivial", ())}
    return {name: ("paper", original / "experiment" / folder / "main.py", "run", args) for name, (folder, args) in found.items()}


def models(size):
    sys.path.insert(0, str(REPO / "model-lab"))
    from cases import make_case
    return {name: ("models", REPO / "model-lab" / f"{name}.py", "run", make_case(name, size, SEED, steps)[0])
            for name, steps in STEPS.items()}


def scikit_learn(folder):
    """The rebuilt loops, with the arguments that scikit-learn's own classes give them."""
    sys.path[:0] = [str(folder / "sklearn-rebuilt"), str(folder / "outside-loops")]
    import warnings
    warnings.simplefilter("ignore")
    import adapters
    from cases_of_loops import CASES
    programs = {}
    for number, (file, function, _) in adapters.REBUILT.items():
        path = folder / "sklearn-rebuilt" / "loops" / f"{file}.py"
        name, library, _, _, run = CASES[number]
        rebuilt = getattr(load(path), function)
        for full in (False, True):
            seen = []

            def record(*args):
                seen.append(pickle.dumps(args))
                return rebuilt(*args)

            adapters.install(number, library, record)
            run(SEED, full)
            programs[f"{name}, {'uses all updates' if full else 'stops by itself'}"] = (
                "scikit-learn", path, function, pickle.loads(seen[0]))
    return programs


def all_programs(original, rebuilt, size):
    programs = small_programs() | paper_programs(original) | models(size)
    if rebuilt:
        # Two modules are called `cases`: load the second one under another name.
        spec = importlib.util.spec_from_file_location("cases_of_loops", rebuilt / "outside-loops" / "cases.py")
        sys.modules["cases_of_loops"] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules["cases_of_loops"])
        programs |= scikit_learn(rebuilt)
    return programs


# ---- one process ----

def load(path):
    spec = importlib.util.spec_from_file_location("program", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def plain(value):
    """`value` as nested tuples of simple values, so that equal results compare equal byte for byte."""
    import numpy as np
    if isinstance(value, (np.ndarray, np.generic)) and value.dtype != object:
        array = np.asarray(value)
        return type(value).__name__, array.dtype.str, array.shape, array.tobytes()
    if isinstance(value, (list, tuple)) or type(value) is np.ndarray:
        return type(value).__name__, tuple(map(plain, value))
    if isinstance(value, (dict, set)):
        return type(value).__name__, tuple(sorted(map(repr, map(plain, value.items() if isinstance(value, dict) else value))))
    if value is None or isinstance(value, (int, float, str, bytes, type, types.BuiltinFunctionType, types.FunctionType)):
        return type(value).__name__, repr(value)
    return type(value).__name__, tuple(map(plain, value.__reduce_ex__(2)[1:3]))


def without_memory_tool():
    """The original's process-memory tool needs a compiled file and is not used here."""
    sys.modules["checkpoint.homegrown_snapshot"] = types.SimpleNamespace(make_snapshotter=lambda step: None)
    import checkpoint
    checkpoint.homegrown_snapshot = sys.modules["checkpoint.homegrown_snapshot"]


def worker(root, file, function, inputs, kill):
    """Run one call in the current folder, which also holds the checkpoints."""
    sys.path[:0] = [root, str(REPO / "model-lab")]
    seen = {"bytes": [], "commit": [], "resumed": 0}
    if root:
        without_memory_tool()
        from checkpoint import persist
        commit, enter, write = persist.Loader.commit, persist.Loader.__enter__, persist.atomic_write_file

        def counted(loader, *values):
            clock = time.perf_counter()
            commit(loader, *values)
            seen["commit"].append(time.perf_counter() - clock)
            if len(seen["commit"]) == kill:
                os.kill(os.getpid(), signal.SIGKILL)

        def noted(loader):
            seen["resumed"] += bool(loader)
            return enter(loader)

        def written(path, data):
            seen["bytes"].append(len(data))
            write(path, data)

        persist.Loader.commit, persist.Loader.__enter__, persist.atomic_write_file = counted, noted, written
    args = pickle.loads(Path(inputs).read_bytes())
    run = getattr(load(file), function)
    clock = time.perf_counter()
    result = run(*args)
    seen["total"] = time.perf_counter() - clock
    Path("answer.pickle").write_bytes(pickle.dumps(seen | {"result": plain(result)}))


def forked(root, file, function, inputs, folder, kill=0):
    """As `call`, in a copy of this process. Much faster, because the libraries are already loaded."""
    folder = Path(folder)
    (folder / "answer.pickle").unlink(missing_ok=True)
    child = os.fork()
    if not child:
        try:
            os.chdir(folder)
            tempfile.tempdir = str(folder)
            os.dup2(os.open(os.devnull, os.O_WRONLY), 2)
            worker(root, file, function, inputs, kill)
            os._exit(0)
        except BaseException as error:
            (folder / "error.txt").write_text(f"{type(error).__name__}: {error}")
            os._exit(3)
    status = os.waitstatus_to_exitcode(os.waitpid(child, 0)[1])
    if status == -signal.SIGKILL:
        return None
    return pickle.loads((folder / "answer.pickle").read_bytes()) if status == 0 else (folder / "error.txt").read_text()


def call(root, file, function, inputs, folder, fixes="", kill=0):
    """What the worker saw, None if it was killed, or the last line of its error. In a new Python."""
    answer = Path(folder) / "answer.pickle"
    answer.unlink(missing_ok=True)
    env = os.environ | {"TMPDIR": str(folder), "PYTHIA_FIXES": fixes}
    done = subprocess.run([sys.executable, "-W", "ignore", __file__, "--worker", root, str(file), function, str(inputs), str(kill)],
                          cwd=folder, env=env, capture_output=True, text=True)
    if done.returncode == -signal.SIGKILL:
        return None
    return pickle.loads(answer.read_bytes()) if done.returncode == 0 else done.stderr.strip().splitlines()[-1]


def generate(root, kind, work):
    """Write the checkpointing version of every program in `work`/programs.json. Runs in its own process."""
    sys.path[:0] = [root, str(REPO / "model-lab")]
    os.chdir(root)                            # Pythia looks for its type notes here
    without_memory_tool()
    from pythia import ast_transform
    from pythia.analysis import analyze_and_transform
    report = {}
    for name, (path, function, out) in json.loads((Path(work) / "programs.json").read_text()).items():
        clock = time.perf_counter()
        text = ast_transform.transform(Path(path), None) if kind == "locals" else analyze_and_transform(Path(path), function, simplify=False)
        seconds = time.perf_counter() - clock
        target = Path(work) / kind / out / "program.py"
        target.parent.mkdir(parents=True)
        target.write_text(text)
        saved, = [n for n in ast.walk(ast.parse(text)) if isinstance(n, ast.Call) and ast.unparse(n.func) == "transaction.commit"]
        names = [a.id if isinstance(a, ast.Name) else a.args[0].value for a in saved.args]
        report[name] = {"names": names, "text": text, "analysis seconds": seconds}
    print(json.dumps(report))


def prepare(options, versions, work):
    """Inputs, checkpointing versions and uninterrupted results of all programs."""
    programs = all_programs(options.original, options.rebuilt, options.size)
    programs = {name: p for name, p in programs.items() if options.only in f"{p[0]}: {name}"}
    listed = {}
    for n, (name, (group, path, function, args)) in enumerate(programs.items()):
        (work / f"{n}.pickle").write_bytes(pickle.dumps(args))
        listed[name] = (str(path), function, str(n))
    (work / "programs.json").write_text(json.dumps(listed))
    roots = {"original": str(options.original), "fixed": str(REPO / "pythia-fixed")}

    def write(version):
        copy, fixes = VERSIONS[version]
        done = subprocess.run([sys.executable, "-W", "ignore", __file__, "--generate", roots[copy], version, str(work)],
                              env=os.environ | {"PYTHIA_FIXES": fixes}, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr[-3000:]
        return json.loads(done.stdout)

    def expected(name):
        with tempfile.TemporaryDirectory() as folder:
            return call("", listed[name][0], listed[name][1], work / f"{listed[name][2]}.pickle", folder)

    with ThreadPoolExecutor(os.cpu_count()) as pool:
        code = dict(zip(versions, pool.map(write, versions)))
        right = dict(zip(listed, pool.map(expected, listed)))

    for name, answer in right.items():
        assert isinstance(answer, dict), f"{name}: {answer}"
    return programs, code, {name: r["result"] for name, r in right.items()}


# ---- the two measurements ----

def crash_all(root, original_file, file, function, inputs, work, right, group):
    """Crash one version of one program after several updates. Prints what happened."""
    sys.path[:0] = [root, str(REPO / "model-lab")]
    right = pickle.loads(Path(right).read_bytes())
    without_memory_tool()
    from checkpoint import persist                                              # noqa: F401
    load(original_file)                       # loads the libraries that the program uses

    def run(folder, kill=0):
        # A copy of a process has the same memory addresses, and the original recognises a restart by
        # the printed form of all variables. Loops inside loops print such an address: use a new Python.
        if group == "case 2":
            return call(root, file, function, inputs, folder, os.environ["PYTHIA_FIXES"], kill)
        return forked(root, file, function, inputs, folder, kill)

    with tempfile.TemporaryDirectory(dir=work) as folder:
        whole = run(folder)
    if isinstance(whole, str):
        return print(json.dumps({"without a crash": whole, "crashes": 0, "wrong after update": []}))
    updates = len(whole["commit"])
    record = {"without a crash": "right" if whole["result"] == right else "wrong", "updates": updates,
              "saves": len(whole["bytes"]), "bytes": sum(whole["bytes"]), "largest": max(whole["bytes"], default=0)}
    outcome = {}
    crashes = () if group == "none" else {*range(1, min(updates, 8) + 1), updates // 2, updates - 1, updates} - {0, -1}
    for k in sorted(crashes):
        with tempfile.TemporaryDirectory(dir=work) as folder:
            assert run(folder, k) is None, f"not killed after update {k}"
            again = run(folder)
        outcome[k] = (again if isinstance(again, str) else "right" if again["result"] == right else "wrong",
                      0 if isinstance(again, str) else again["resumed"])
    print(json.dumps(record | {
        "crashes": len(outcome), "wrong after update": [k for k, (o, _) in outcome.items() if o != "right"],
        "errors": sorted({o for o, _ in outcome.values()} - {"right", "wrong"}),
        "continued from a save": sum(r > 0 for _, r in outcome.values())}))


def crashes(options, work):
    versions = list(VERSIONS)
    programs, code, right = prepare(options, versions, work)
    roots = {"original": str(options.original), "fixed": str(REPO / "pythia-fixed")}
    number = {name: str(n) for n, name in enumerate(programs)}
    for name, result in right.items():
        (work / f"{number[name]}.right").write_bytes(pickle.dumps(result))
    small = ("case 1", "case 2", "case 3", "care", "limit")

    def test(task):
        name, version = task
        group, path, function, _ = programs[name]
        copy, fixes = VERSIONS[version]
        record = {"program": name, "group": group, "version": version, "names": code[version][name]["names"],
                  "same code as the original": code[version][name]["text"] == code["original"][name]["text"]}
        n = number[name]
        what = "none" if version == "locals" and group not in small else group      # only its size is needed
        done = subprocess.run([sys.executable, "-W", "ignore", __file__, "--crash", roots[copy], str(path),
                               str(work / version / n / "program.py"), function, str(work / f"{n}.pickle"), str(work),
                               str(work / f"{n}.right"), what], capture_output=True, text=True,
                              env=os.environ | {"PYTHIA_FIXES": fixes})
        assert done.returncode == 0, f"{task}: {done.stderr[-2000:]}"
        return record | json.loads(done.stdout.splitlines()[-1])

    tasks = [(name, version) for name in programs for version in versions
             if programs[name][0] in small or version in ("original", "locals", "fix 1", "fixes 1+2", "fixed")
             or code[version][name]["text"] != code["original"][name]["text"]]
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        return list(pool.map(test, tasks))


def serve(root, original_file, file, function, inputs):
    """Load the libraries once, then run the program in a copy of this process for every line of input."""
    sys.path[:0] = [root, str(REPO / "model-lab")]
    without_memory_tool()
    from checkpoint import persist                                              # noqa: F401
    load(original_file)
    print("ready", flush=True)
    for folder in sys.stdin:
        answer = forked(root, file, function, inputs, folder.strip())
        print(json.dumps({"error": answer} if isinstance(answer, str) else
                         {k: answer[k] for k in ("commit", "total", "bytes")}), flush=True)


def times(options, work):
    versions = ["original", "fixes 1+2", "fixed"]
    programs, code, _ = prepare(options, versions, work)
    roots = {"original": str(options.original), "fixed": str(REPO / "pythia-fixed")}
    records = []
    for n, (name, (group, path, function, _)) in enumerate(programs.items()):
        if group in ("care", "limit"):
            continue
        servers = {}
        for version in versions:
            copy, fixes = VERSIONS[version]
            servers[version] = subprocess.Popen(
                [sys.executable, "-W", "ignore", __file__, "--serve", roots[copy], str(path),
                 str(work / version / str(n) / "program.py"), function, str(work / f"{n}.pickle")],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                env=os.environ | {"PYTHIA_FIXES": fixes})
        for server in servers.values():
            assert server.stdout.readline() == "ready\n", name
        seen = {v: [] for v in versions}
        for turn in range(options.runs):
            for version in versions[turn % 3:] + versions[:turn % 3]:
                with tempfile.TemporaryDirectory(dir=work) as folder:
                    print(folder, file=servers[version].stdin, flush=True)
                    seen[version].append(json.loads(servers[version].stdout.readline()))
        for version, runs in seen.items():
            servers[version].communicate()
            if "error" in runs[0]:
                continue
            records.append({"program": name, "group": group, "version": version, "updates": len(runs[0]["commit"]),
                            "saves": len(runs[0]["bytes"]), "bytes": sum(runs[0]["bytes"]),
                            "analysis seconds": round(code[version][name]["analysis seconds"], 3),
                            "ms per save call": round(1000 * statistics.median(statistics.median(r["commit"]) for r in runs), 4),
                            "ms for all save calls": round(1000 * statistics.median(sum(r["commit"]) for r in runs), 3),
                            "ms for the run": round(1000 * statistics.median(r["total"] for r in runs), 3)})
    return records


def main():
    if sys.argv[1] == "--worker":
        return worker(*sys.argv[2:6], int(sys.argv[6]))
    if sys.argv[1] == "--generate":
        return generate(*sys.argv[2:])
    if sys.argv[1] == "--serve":
        return serve(*sys.argv[2:])
    if sys.argv[1] == "--crash":
        return crash_all(*sys.argv[2:])
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("crashes", "times"))
    parser.add_argument("original", type=lambda p: Path(p).resolve())
    parser.add_argument("--rebuilt", type=lambda p: Path(p).resolve())
    parser.add_argument("--size", default="2048", help="rows for the twelve training programs")
    parser.add_argument("--runs", type=int, default=9)
    parser.add_argument("--only", default="", help="only programs whose group or name contains this")
    parser.add_argument("--out", type=lambda p: Path(p).resolve())
    options = parser.parse_args()
    with tempfile.TemporaryDirectory(dir="/dev/shm") as work:
        records = globals()[options.what](options, Path(work))
    for r in records:
        print(*(v for k, v in r.items() if k != "group"), sep=" | ")
    if options.out:
        options.out.write_text(json.dumps(records, indent=1) + "\n")


if __name__ == "__main__":
    main()
