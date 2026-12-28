"""Crash the 16 scikit-learn loops and compare the recovered result with the original one.

    python crash_test.py [--unseen] [--loops 1,3] [--out FILE]

scikit-learn 1.5.0 is used as installed: no line of its files is changed. For every loop,
setting and mode, a process is killed (SIGKILL) right after a chosen save. A new process then
runs the same call again. It must continue from that save and give the original result, byte for byte.

Modes: `pythia15`; `no table`, the same without its table of scikit-learn functions; `locals` (every
assigned local, as in the paper's baseline); `locals and arguments`; and for the 8 drawn loops `manual` (manual_state.py) and `without NAME`: the manual list with one name left out. The
last kind checks the test itself: a missing name should be noticed.
The baselines write a full copy of their names. Pythia 1.5 writes an argument only if it changed.

To save the import time of scikit-learn, every run is a copy (fork) of a Python process that has
only imported it. The crashed run and the recovering run come from two different such processes.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib
import json
import os
from pathlib import Path
import pickle
import platform
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), os.environ.get("PYTHIA15", str(HERE.parent / "pythia-1.5"))]
SEEDS = (11, 29, 47)
UNSEEN = "--unseen" in sys.argv          # the loops of cases_unseen.py instead of scikit-learn's


def plain_loader(loader):
    """For the baselines: write a full copy of every saved name, as the paper's run-time does."""
    class Plain(loader):
        encode = staticmethod(lambda everything: pickle.dumps(everything, protocol=5))
        decode = staticmethod(pickle.loads)

    return Plain


def worker(number, mode, seed, full, kill, folder):
    """Run one call. mode "original" is untouched scikit-learn. kill=0: no crash."""
    import numpy as np
    CASES = importlib.import_module("cases_unseen" if UNSEEN else "cases").CASES
    from manual_state import MANUAL
    name, module, function, line, run = CASES[number]
    report = {"sizes": [], "resumed": 0}
    if mode != "original":
        from pythia15 import effects, persist, transform
        save = None
        if mode == "no table":
            effects.SCIKIT_LEARN.clear()
        elif mode not in ("pythia15", "strict", "inputs"):
            persist.Loader = plain_loader(persist.Loader)
            import inspect
            from pythia15.analysis import choose
            library = importlib.import_module(module)
            if mode in ("locals", "locals and arguments"):
                save = choose(inspect.getsource(library), vars(library), function, line).locals
                if mode == "locals and arguments":
                    save = sorted({*save, *inspect.signature(inspect.unwrap(getattr(library, function))).parameters})
            else:
                left_out = mode.removeprefix("without ")
                save = [n for part in MANUAL[name].values() for n in part if n != left_out]
        version = {"strict": "strict", "inputs": "inputs"}.get(mode, "static")
        if version == "strict":               # the run-time code of the original, see pythia15/strict.py
            from pythia15.strict import original_persist
            persist = original_persist()
            tempfile.tempdir = folder
            os.chdir(folder)
        commit, begin = persist.Loader.commit, persist.Loader.__init__

        def counted(loader, *values):
            commit(loader, *values)
            report["sizes"].append(loader.filename.stat().st_size if version == "strict" else loader.last_size)
            if len(report["sizes"]) == kill:
                os.kill(os.getpid(), signal.SIGKILL)

        def noted(loader, *arguments):
            begin(loader, *arguments)
            report["resumed"] += bool(loader) if version == "strict" else loader.saves

        persist.Loader.commit, persist.Loader.__init__ = counted, noted
        report["save"] = transform.checkpoint(module, function, line, folder, save,
                                              *(() if version == "static" else (version,)))[1]
    start = time.perf_counter()
    result = run(seed, full)
    report["seconds"] = time.perf_counter() - start
    parts = result if isinstance(result, tuple) else (result,)
    report["result"] = [(a.dtype.str, a.shape, a.tobytes()) for a in map(np.asarray, parts)]
    (Path(folder) / "report.pickle").write_bytes(pickle.dumps(report))


class Server:
    """A Python process with scikit-learn imported. It forks a fresh copy of itself for every run."""

    def __init__(self):
        environment = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        self.process = subprocess.Popen([sys.executable, __file__, "--server", *(["--unseen"] if UNSEEN else [])], env=environment, text=True,
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def run(self, folder, *task):
        """The report of one run, or "killed", or the last line of its error message."""
        out, errors = Path(folder) / "report.pickle", Path(folder) / "errors.txt"
        out.unlink(missing_ok=True)
        print(json.dumps([*task, str(folder)]), file=self.process.stdin, flush=True)
        code = int(self.process.stdout.readline())
        if code == -signal.SIGKILL:
            return "killed"
        if code:
            return (errors.read_text().strip().splitlines() or ["?"])[-1][:200]
        return pickle.loads(out.read_bytes())


def serve():
    if UNSEEN:
        import ot, skimage.morphology, statsmodels.api                                              # noqa: E401, F401
    import sklearn.cluster, sklearn.covariance, sklearn.cross_decomposition, sklearn.decomposition  # noqa: E401
    import sklearn.ensemble, sklearn.linear_model, sklearn.manifold                                 # noqa: E401
    for line in sys.stdin:
        task = json.loads(line)
        child = os.fork()
        if child == 0:
            errors = os.open(Path(task[-1]) / "errors.txt", os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
            os.dup2(errors, 1)
            os.dup2(errors, 2)
            os.environ["PYTHIA_CHECKPOINTS"] = task[-1]
            code = 1
            try:
                worker(*task)
                code = 0
            except BaseException:
                traceback.print_exc()
                sys.stderr.flush()
            os._exit(code)
        print(os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]), flush=True)


def trimmed_mean(sizes):
    """Without the first two and last two saves, if enough remain."""
    middle = sizes[2:-2] if len(sizes) > 6 else sizes
    return sum(middle) / len(middle)


mine = threading.local()


def servers():
    if not hasattr(mine, "pair"):
        mine.pair = Server(), Server()
    return mine.pair


def crash(number, mode, seed, full, kill, original):
    with tempfile.TemporaryDirectory() as folder:
        crashed, recovering = servers()
        first = crashed.run(folder, number, mode, seed, full, kill)
        if first != "killed":
            return {"after_save": kill, "outcome": "not killed", "detail": str(first)[:200]}
        second = recovering.run(folder, number, mode, seed, full, 0)
    if isinstance(second, str):
        return {"after_save": kill, "outcome": "stops with an error", "detail": second}
    if second["resumed"] == 0:
        return {"after_save": kill, "outcome": "did not continue from the save"}
    same = second["result"] == original
    return {"after_save": kill, "outcome": "recovers correctly" if same else "silently wrong"}


def original_result(task):
    number, full = task
    with tempfile.TemporaryDirectory() as folder:
        results = [server.run(folder, number, "original", SEEDS[0], full, 0)["result"] for server in servers()]
    assert results[0] == results[1], f"loop {number}: the original is not repeatable"
    return results[0]


def one_loop(number, mode, full, original):
    with tempfile.TemporaryDirectory() as folder:
        plain = servers()[0].run(folder, number, mode, SEEDS[0], full, 0)
    record = {"loop": number, "mode": mode, "setting": "full" if full else "stops"}
    if isinstance(plain, str):
        return {**record, "normal_run": plain, "crashes": []}
    saves = len(plain["sizes"])
    record.update(saved_names=plain["save"], saves=saves,
                  normal_run="same" if plain["result"] == original else "different",
                  bytes_per_save=[trimmed_mean(plain["sizes"])] if saves else [])
    points = sorted({1, max(1, saves // 2), max(1, saves - 1), saves} - {0})
    if mode.startswith("without"):
        points = sorted({max(1, saves // 2), saves} - {0})
    record["crashes"] = [crash(number, mode, SEEDS[0], full, k, original) for k in points]
    if not mode.startswith("without"):
        for seed in SEEDS[1:]:
            with tempfile.TemporaryDirectory() as folder:
                other = servers()[0].run(folder, number, mode, seed, full, 0)
                record["bytes_per_save"].append(trimmed_mean(other["sizes"]))
    return record


def main():
    if sys.argv[1:2] == ["--server"]:
        return serve()
    cases = importlib.import_module("cases_unseen" if UNSEEN else "cases")
    CASES, DRAWN = cases.CASES, cases.DRAWN
    from manual_state import MANUAL
    parser = argparse.ArgumentParser()
    parser.add_argument("--loops", default=",".join(map(str, CASES)))
    parser.add_argument("--unseen", action="store_true")
    parser.add_argument("--modes", help="for example strict,inputs. strict needs ORIGINAL_PYTHIA, see pythia15/strict.py")
    parser.add_argument("--out", type=Path, default=HERE / f"results/crash-test{'-unseen' if UNSEEN else ''}.json")
    args = parser.parse_args()
    tasks = []
    for number in map(int, args.loops.split(",")):
        modes = ["pythia15", "inputs", *(["strict"] if "ORIGINAL_PYTHIA" in os.environ else []), "no table", "locals",
                 "locals and arguments"]
        if UNSEEN:
            modes.remove("no table")          # these loops do not call scikit-learn
        if number in DRAWN:
            names = [n for part in MANUAL[CASES[number][0]].values() for n in part]
            modes += ["manual", *(f"without {n}" for n in names)]
        if args.modes:
            modes = args.modes.split(",")
        tasks += [(number, mode, full) for mode in modes for full in (False, True)]
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        pairs = sorted({(number, full) for number, _, full in tasks})
        originals = dict(zip(pairs, pool.map(original_result, pairs)))
        records = list(pool.map(lambda t: one_loop(*t, originals[t[0], t[2]]), tasks))
    import numpy, scipy, sklearn
    report = {"python": platform.python_version(), "scikit_learn": sklearn.__version__, "numpy": numpy.__version__,
              "scipy": scipy.__version__, "seeds": SEEDS, "records": records}
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    for r in records:
        print(r["loop"], CASES[r["loop"]][0], r["mode"], r["setting"], r["normal_run"], r.get("saves"),
              [round(b) for b in r.get("bytes_per_save", [])],
              [(c["after_save"], c["outcome"], c.get("detail", "")) for c in r["crashes"]])


if __name__ == "__main__":
    main()
