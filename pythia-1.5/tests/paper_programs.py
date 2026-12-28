"""Crash the four programs of the paper after every save, with the original Pythia and Pythia 1.5.

    python paper_programs.py PYTHIA_FOLDER [--out FILE]

PYTHIA_FOLDER is an unchanged copy of the original (revision 7105170). "selective" and "locals" are
written and run by the original's own code; "pythia 1.5" by ours. A process is killed (SIGKILL)
right after save k, a new process runs the same call, and the results are compared byte for byte.
The inputs are small and made here, so the sizes are not those of the paper.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import pickle
import random
import signal
import subprocess
import sys
import tempfile
import types

HERE = Path(__file__).resolve()
PYTHIA15 = os.environ.get("PYTHIA15", str(HERE.parents[1]))      # another copy, with only the version "pythia 1.5"
MODES = ("selective", "locals", "strict", "pythia 1.5", "inputs")
OWN = {"strict": "strict", "pythia 1.5": "static", "inputs": "inputs"}
if not (Path(PYTHIA15) / "pythia15/strict.py").exists():
    MODES, OWN = ("selective", "locals", "pythia 1.5"), {"pythia 1.5": "static"}
CASES = {
    "k_means, converges": ("k_means", 1000),
    "k_means, reaches its maximum": ("k_means", 6),
    "omp": ("omp", 6),
    "pivoter": ("pivoter", None),
    "trivial": ("trivial", None),
}


def arguments(program, setting):
    import numpy as np
    rng = np.random.default_rng(3)
    if program == "k_means":
        centers = rng.normal(size=(5, 2)) * 3
        return centers[rng.integers(0, 5, 300)] + rng.normal(size=(300, 2)) * 1.8, 5, setting
    if program == "omp":
        features = rng.normal(size=(60, 12))
        return features, features[:, [1, 4, 7]] @ [3.0, -2.0, 1.0] + 5, setting
    if program == "pivoter":
        numbers, graph = random.Random(3), {k: set() for k in range(12)}
        for a in range(12):
            for b in range(a):
                if numbers.random() < 0.5 or b == 0:
                    graph[a].add(b)
                    graph[b].add(a)
        return graph, 0
    return ()


def worker(pythia, folder, mode, case, kill):
    """Run one call in `folder` and print the sizes of the saves and the result."""
    sys.path[:0] = [PYTHIA15, str(pythia)]
    import importlib.util
    program, setting = CASES[case]
    path = folder / program / f"{mode.replace(' ', '_').replace('.', '')}.py"
    sizes, started = [], [0]
    if mode in ("pythia 1.5", "inputs"):
        from pythia15 import persist
        size = lambda loader: loader.last_size                                       # noqa: E731
    elif mode != "original":
        # Its process-memory tool needs a compiled file and is not used here.
        sys.modules["checkpoint.homegrown_snapshot"] = types.SimpleNamespace(make_snapshotter=lambda step: None)
        import checkpoint
        checkpoint.homegrown_snapshot = sys.modules["checkpoint.homegrown_snapshot"]
        from checkpoint import persist
        size = lambda loader: loader.filename.stat().st_size                         # noqa: E731
    if mode != "original":
        commit, move = persist.Loader.commit, persist.Loader.move

        def counted(loader, *values):
            commit(loader, *values)
            sizes.append(size(loader))
            if len(sizes) == kill:
                os.kill(os.getpid(), signal.SIGKILL)

        def noted(loader):
            started[0] += 1
            return move(loader)

        persist.Loader.commit, persist.Loader.move = counted, noted
    spec = importlib.util.spec_from_file_location("program", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module.run(*arguments(program, setting))
    (folder / "answer.pickle").write_bytes(pickle.dumps((pickle.dumps(result), sizes, started[0])))


def call(pythia, folder, mode, case, kill=0):
    """The worker's answer, or None if it was killed. `folder` also holds the checkpoints."""
    environment = os.environ | {"TMPDIR": str(folder), "PYTHIA_CHECKPOINTS": str(folder),
                                "ORIGINAL_PYTHIA": str(pythia), "OPENBLAS_NUM_THREADS": "1"}
    answer = folder / "answer.pickle"
    answer.unlink(missing_ok=True)
    done = subprocess.run([sys.executable, HERE, pythia, "--worker", folder, mode, case, str(kill)],
                          cwd=folder, env=environment, capture_output=True, text=True)
    if done.returncode == -signal.SIGKILL:
        return None
    if done.returncode:
        raise RuntimeError(done.stderr[-600:])
    return pickle.loads(answer.read_bytes())


def write_programs(pythia, folder):
    """The original program and its three checkpointing versions, in `folder`/PROGRAM."""
    sys.path[:0] = [PYTHIA15, str(pythia)]
    os.chdir(pythia)                      # the original looks for its type notes here
    import importlib.util
    from pythia import ast_transform
    from pythia.analysis import analyze_and_transform
    from pythia15.analysis import choose
    from pythia15.transform import instrument, marked_line
    for program in sorted({p for p, _ in CASES.values()}):
        place = folder / program
        place.mkdir()
        path = place / "original.py"
        path.write_text((pythia / "experiment" / program / "main.py").read_text())
        source = path.read_text()
        (place / "selective.py").write_text(analyze_and_transform(path, "run", simplify=False))
        (place / "locals.py").write_text(ast_transform.transform(path, dirty_map=None))
        spec = importlib.util.spec_from_file_location("program", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        line = marked_line(source, "run")
        choice = choose(source, vars(module), "run", line)
        for mode, version in OWN.items():
            (place / f"{mode.replace(' ', '_').replace('.', '')}.py").write_text(
                instrument(source, "run", line, choice.save, choice.changed, choice.last, *(() if version == "static" else (version,))))


def try_mode(pythia, programs, case, mode, expected):
    program = CASES[case][0]

    def fresh(root):
        place = Path(root) / program
        place.mkdir()
        for path in (programs / program).glob("*.py"):
            (place / path.name).write_bytes(path.read_bytes())
        return Path(root)

    with tempfile.TemporaryDirectory() as root:
        result, sizes, _ = call(pythia, fresh(root), mode, case)
    record = {"case": case, "mode": mode, "saves": len(sizes), "same result without a crash": result == expected,
              "mean bytes": round(sum(sizes) / len(sizes)), "crashes": 0, "wrong after save": []}
    points = sorted({*range(1, min(len(sizes), 8) + 1), len(sizes) // 2, len(sizes) - 1, len(sizes)} - {0})
    for k in points:
        with tempfile.TemporaryDirectory() as root:
            folder = fresh(root)
            assert call(pythia, folder, mode, case, kill=k) is None
            result, later, resumed = call(pythia, folder, mode, case)
        # Without names to restore, Pythia 1.5 does not call move().
        assert (resumed or program == "trivial") and len(later) == len(sizes) - k, "did not continue from the save"
        record["crashes"] += 1
        if result != expected:
            record["wrong after save"].append(k)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pythia", type=lambda p: Path(p).resolve())
    parser.add_argument("--out", type=Path)
    parser.add_argument("--worker", nargs=4)
    options = parser.parse_args()
    if options.worker:
        folder, mode, case, kill = options.worker
        return worker(options.pythia, Path(folder), mode, case, int(kill))
    out = options.out and options.out.resolve()
    with tempfile.TemporaryDirectory() as root:
        programs = Path(root)
        write_programs(options.pythia, programs)
        expected = {case: call(options.pythia, programs, "original", case)[0] for case in CASES}
        jobs = [(case, mode) for case in CASES for mode in MODES]
        with ThreadPoolExecutor(os.cpu_count()) as pool:
            records = list(pool.map(lambda j: try_mode(options.pythia, programs, *j, expected[j[0]]), jobs))
    for r in records:
        print(f"{r['case']:30} {r['mode']:11} saves {r['saves']:4}  mean bytes {r['mean bytes']:6}  crashes {r['crashes']:2}"
              f"  wrong after save {r['wrong after save'] or '-'}"
              + ("" if r["same result without a crash"] else "  DIFFERENT WITHOUT A CRASH"))
    if out:
        out.write_text(json.dumps(records, indent=1) + "\n")


if __name__ == "__main__":
    main()
