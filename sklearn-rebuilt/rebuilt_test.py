"""Test the 16 scikit-learn loops rebuilt for the original Pythia.

    python rebuilt_test.py PYTHIA_FOLDER [--loops 1,3] [--out FILE]

PYTHIA_FOLDER is an unchanged copy of the original (revision 7105170). For every loop:
1. scikit-learn's own class calls the rebuilt loop, and the result must equal scikit-learn's, byte for byte;
2. the original Pythia ("selective" and "locals") and Pythia 1.5 write checkpointing versions of the
   rebuilt loop, and `installed` is Pythia 1.5 on scikit-learn's own loop;
3. a process is killed (SIGKILL) after the first, middle, last but one and last save, a new one
   makes the same call, and the result is compared again.
Inputs and settings are those of ../outside-loops/cases.py.
"""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import types
import warnings

HERE = Path(__file__).resolve().parent
PYTHIA = Path(os.environ.get("ORIGINAL_PYTHIA", "."))
sys.path[:0] = [str(HERE), str(HERE.parent / "outside-loops"), os.environ.get("PYTHIA15", str(HERE.parent / "pythia-1.5"))]
from forks import serve, servers                                           # noqa: E402

SEEDS = (11, 29, 47)
MODES = ("selective", "locals", "strict", "pythia 1.5", "inputs", "installed")
VERSIONS = {"strict": "strict", "pythia 1.5": "static", "inputs": "inputs"}
if "PYTHIA15" in os.environ and not (Path(os.environ["PYTHIA15"]) / "pythia15/strict.py").exists():
    MODES = ("selective", "locals", "pythia 1.5", "installed")      # an earlier copy has only one version


def load(path):
    spec = importlib.util.spec_from_file_location("rebuilt", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def original_persist():
    """The run-time part of the original. Its process-memory tool needs a compiled file and is not used."""
    sys.path.insert(0, str(PYTHIA))
    sys.modules["checkpoint.homegrown_snapshot"] = types.SimpleNamespace(make_snapshotter=lambda step: None)
    import checkpoint
    checkpoint.homegrown_snapshot = sys.modules["checkpoint.homegrown_snapshot"]
    from checkpoint import persist
    return persist


def worker(number, mode, seed, full, kill, generated, folder):
    warnings.simplefilter("ignore")
    import numpy as np
    import adapters
    from cases import CASES
    os.chdir(folder)
    tempfile.tempdir = folder                 # where the original keeps its checkpoints
    _, library, name, line, run = CASES[number]
    report = {"sizes": [], "resumed": 0}
    if mode not in ("scikit-learn", "rebuilt"):
        persist = original_persist() if mode in ("selective", "locals", "strict") else importlib.import_module("pythia15.persist")
        commit, enter = persist.Loader.commit, persist.Loader.__enter__

        def counted(loader, *values):
            commit(loader, *values)
            report["sizes"].append(getattr(loader, "last_size", 0) or loader.filename.stat().st_size)
            if len(report["sizes"]) == kill:
                os.kill(os.getpid(), signal.SIGKILL)

        def noted(loader):
            entered = enter(loader)
            report["resumed"] += bool(loader)
            return entered

        persist.Loader.commit, persist.Loader.__enter__ = counted, noted
    if mode == "installed":
        from pythia15.transform import checkpoint
        report["save"] = checkpoint(library, name, line, folder)[1]
    elif mode != "scikit-learn":
        module = load(Path(generated) / f"{number}-{mode}.py")
        adapters.install(number, library, getattr(module, adapters.REBUILT[number][1]))
    result = run(seed, full)
    parts = result if isinstance(result, tuple) else (result,)
    report["result"] = [(a.dtype.str, a.shape, a.tobytes()) for a in map(np.asarray, parts)]
    return report


def generate(folder):
    """Write the rebuilt loops and their checkpointing versions. Returns the names each one saves."""
    import adapters
    from pythia15.analysis import choose
    from pythia15.transform import instrument, marked_line
    sys.path.insert(0, str(PYTHIA))
    os.chdir(PYTHIA)                          # the original looks for its type notes here
    from pythia import ast_transform
    from pythia.analysis import analyze_and_transform
    names = {}
    for number, (file, function, _) in adapters.REBUILT.items():
        path = folder / f"{number}-rebuilt.py"
        path.write_text((HERE / "loops" / f"{file}.py").read_text())
        source = path.read_text()
        texts = {"selective": analyze_and_transform(path, function, simplify=False),
                 "locals": ast_transform.transform(path, dirty_map=None)}
        for mode, text in texts.items():
            names[number, mode] = next([a.id for a in n.args] for n in ast.walk(ast.parse(text)) if isinstance(n, ast.Call)
                                       and ast.unparse(n.func) == "transaction.commit")
        line = marked_line(source, function)
        choice = choose(source, vars(load(path)), function, line)
        for mode, version in VERSIONS.items():
            if version == "static" or "version" in instrument.__code__.co_varnames:      # earlier copies have only one
                more = (version,) if version != "static" else ()
                texts[mode] = instrument(source, function, line, choice.save, choice.changed, choice.last, *more)
                names[number, mode] = [n for n in choice.save if n not in choice.last]
        names[number, "last update"] = choice.last
        for mode, text in texts.items():
            (folder / f"{number}-{mode}.py").write_text(text)
    return names


def test(number, mode, full, generated):
    first, second = servers(__file__)
    record = {"loop": number, "mode": mode, "setting": "full" if full else "stops"}

    def run(server, mode, seed, kill=0, folder=None):
        with tempfile.TemporaryDirectory() as new:
            return server.run(folder or new, number, mode, seed, full, kill, str(generated))

    expected = {seed: run(first, "scikit-learn", seed)["result"] for seed in SEEDS}
    if mode == "rebuilt":
        same = [isinstance(r := run(second, mode, seed), dict) and r["result"] == expected[seed] for seed in SEEDS]
        return {**record, "same_as_scikit_learn": same}
    plain = [run(second, mode, seed) for seed in SEEDS]
    if isinstance(plain[0], str):
        return {**record, "error": plain[0], "crashes": []}
    record["same_as_scikit_learn"] = [p["result"] == expected[s] for p, s in zip(plain, SEEDS)]
    record["bytes_per_save"] = [round(sum(p["sizes"]) / len(p["sizes"])) for p in plain]
    saves = record["saves"] = len(plain[0]["sizes"])
    record["crashes"] = []
    for kill in sorted({1, max(1, saves // 2), max(1, saves - 1), saves}):
        with tempfile.TemporaryDirectory() as folder:
            crashed = run(first, mode, SEEDS[0], kill, folder)
            again = run(second, mode, SEEDS[0], 0, folder) if crashed == "killed" else f"not killed: {crashed}"
        if isinstance(again, str):
            outcome = "stops: " + again
        elif not again["resumed"]:
            outcome = "starts again from the beginning"
        else:
            outcome = "correct" if again["result"] == expected[SEEDS[0]] else "silently wrong"
        record["crashes"].append({"after_save": kill, "outcome": outcome})
    return record


def main():
    if sys.argv[1:] == ["--server"]:
        import sklearn.cluster, sklearn.covariance, sklearn.cross_decomposition, sklearn.decomposition  # noqa: E401
        import sklearn.ensemble, sklearn.linear_model, sklearn.manifold                                 # noqa: E401, F401
        return serve(worker, 60)
    from cases import CASES
    global PYTHIA
    parser = argparse.ArgumentParser()
    parser.add_argument("pythia", type=lambda p: Path(p).resolve())
    parser.add_argument("--loops", default=",".join(map(str, CASES)))
    parser.add_argument("--out", type=lambda p: Path(p).resolve())
    options = parser.parse_args()
    PYTHIA = options.pythia
    os.environ["ORIGINAL_PYTHIA"] = str(PYTHIA)
    with tempfile.TemporaryDirectory() as folder:
        names = generate(Path(folder))
        tasks = [(n, mode, full) for n in map(int, options.loops.split(",")) for mode in ("rebuilt", *MODES)
                 for full in (False, True)]
        with ThreadPoolExecutor(os.cpu_count()) as pool:
            records = list(pool.map(lambda t: test(*t, folder), tasks))
    for r in records:
        r["name"] = CASES[r["loop"]][0]
        r["saved_names"] = names.get((r["loop"], r["mode"]))
        if r["mode"] in ("pythia 1.5", "inputs"):
            r["saved_at_last_update"] = names[r["loop"], "last update"]
        print(r["loop"], r["name"], r["mode"], r["setting"], r.get("error") or r["same_as_scikit_learn"], r.get("bytes_per_save"),
              [(c["after_save"], c["outcome"][:90]) for c in r.get("crashes", [])], r["saved_names"] or "")
    if options.out:
        options.out.write_text(json.dumps(records, indent=1) + "\n")


if __name__ == "__main__":
    main()
