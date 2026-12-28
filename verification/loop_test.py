"""Crash any training loop with the original Pythia and with several versions of Pythia 1.5.

    python loop_test.py LOOPS.py [--versions original,strict,static,running,locals] [--only NAME] [--folder DIR] [--out FILE]

LOOPS.py lists the loops, see own_programs.py. A process is killed (SIGKILL) right after save k. A new
process makes the same call, must continue from the save, and its result is compared byte for byte
with a run without checkpoints. k is every one of the first 5 saves, the middle one, and the last two.

  original   the original Pythia, for our own programs with type notes. It needs ORIGINAL_PYTHIA
  strict     Pythia 1.5 that behaves like the original. It needs ORIGINAL_PYTHIA
  static     Pythia 1.5, decides everything before the loop
  running    Pythia 1.5 with the running check (commit bb9e2a2). It needs RUNNING, its `pythia-1.5` folder
  locals     saves every assigned variable, the simple method of the paper
`--folder` is where checkpoints are written. Give a folder on a real disk to include the disk's time.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib
import importlib.util
import json
import os
from pathlib import Path
import pickle
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import warnings

HERE = Path(__file__).resolve().parent
STATIC = HERE.parent / "pythia-1.5"


def leaves(value, name="result"):
    """The result as (place, type, bytes) pairs, so that two results can be compared exactly."""
    import numpy as np
    if isinstance(value, np.ndarray) and value.dtype != object:
        return [(name, f"{value.dtype} {value.shape}", value.tobytes())]
    if isinstance(value, (list, tuple)):
        return [leaf for k, part in enumerate(value) for leaf in leaves(part, f"{name}[{k}]")]
    if isinstance(value, dict):
        return [leaf for k in value for leaf in leaves(value[k], f"{name}[{k!r}]")]
    return [(name, type(value).__name__, pickle.dumps(value))]


def load(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def use_original(module, function, folder):
    """Replace a function of our own by the version that the original Pythia writes."""
    pythia = os.environ["ORIGINAL_PYTHIA"]
    sys.path.insert(0, pythia)
    os.chdir(pythia)                          # the original looks for its type notes here
    from pythia.analysis import analyze_and_transform
    path = Path(folder) / f"{module.__name__}_original.py"
    if not path.exists():
        text = analyze_and_transform(Path(module.__file__), function, simplify=False)
        temporary = path.with_suffix(".new")
        temporary.write_text(text)
        temporary.replace(path)
    setattr(module, function, getattr(load(path), function))


def worker(loops, name, version, kill, folder):
    """Run one call and write its report."""
    warnings.simplefilter("ignore")
    folder = Path(folder)
    os.environ["PYTHIA_CHECKPOINTS"] = tempfile.tempdir = str(folder)
    sys.path[:0] = [os.environ["RUNNING"] if version == "running" else str(STATIC), str(Path(loops).parent)]
    module_name, function, line, run = load(loops).LOOPS[name]
    module = importlib.import_module(module_name)
    report = {"sizes": [], "seconds": [], "continued": False}
    if version != "none":
        from pythia15 import persist, transform
        with_original_code = version in ("original", "strict")
        if with_original_code:
            from pythia15.strict import original_persist
            persist = original_persist()
        if version == "original":
            use_original(module, function, folder)
        elif version == "strict":
            transform.checkpoint(module_name, function, line, folder, version="strict")
        elif version == "locals":
            import inspect
            from pythia15.analysis import choose
            source = inspect.getsource(module)
            at = line or transform.marked_line(source, function)
            names = choose(source, vars(module), function, at).locals
            persist.Loader.encode = staticmethod(lambda everything: pickle.dumps(everything, protocol=5))
            persist.Loader.decode = staticmethod(pickle.loads)
            transform.checkpoint(module_name, function, at, folder, names)
        else:
            transform.checkpoint(module_name, function, line, folder)
        os.chdir(folder)
        commit, enter = persist.Loader.commit, persist.Loader.__enter__

        def counted(loader, *values):
            clock = time.perf_counter()
            commit(loader, *values)
            report["seconds"].append(time.perf_counter() - clock)
            report["sizes"].append(loader.filename.stat().st_size if with_original_code else loader.last_size)
            if len(report["sizes"]) == kill:
                os.kill(os.getpid(), signal.SIGKILL)

        def noted(loader):
            report["continued"] |= bool(loader) or bool(getattr(loader, "saves", 0))
            return enter(loader)

        persist.Loader.commit, persist.Loader.__enter__ = counted, noted
    report["result"] = leaves(run(11))
    (folder / "report.pickle").write_bytes(pickle.dumps(report))


def call(loops, name, version, folder, kill=0):
    """The report of one run, "killed", or the last line of its error message."""
    (Path(folder) / "report.pickle").unlink(missing_ok=True)
    environment = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    done = subprocess.run([sys.executable, __file__, str(loops), "--worker", name, version, str(kill), str(folder)],
                          env=environment, capture_output=True, text=True)
    if done.returncode == -signal.SIGKILL:
        return "killed"
    if done.returncode:
        return (done.stderr.strip().splitlines() or ["?"])[-1][:200]
    return pickle.loads((Path(folder) / "report.pickle").read_bytes())


def test(loops, name, version, expected, root):
    record = {"loop": name, "version": version}
    with tempfile.TemporaryDirectory(dir=root) as folder:
        plain = call(loops, name, version, folder)
    if isinstance(plain, str):
        return {**record, "verdict": "refused", "detail": plain}
    saves = len(plain["sizes"])
    if not saves:
        return {**record, "verdict": "the loop was not reached"}
    record |= {"saves": saves, "bytes": round(statistics.mean(plain["sizes"])),
               "milliseconds": round(1000 * statistics.median(plain["seconds"]), 3)}
    if plain["result"] != expected:
        return {**record, "verdict": "WRONG WITHOUT A CRASH"}

    def crash(kill):
        with tempfile.TemporaryDirectory(dir=root) as folder:
            crashed = call(loops, name, version, folder, kill)
            assert crashed == "killed", crashed
            again = call(loops, name, version, folder)
        if isinstance(again, str):
            return "stops: " + again
        if again["result"] != expected:
            return "WRONG"
        return "correct" if again["continued"] else "started again"

    points = sorted({*range(1, min(saves, 5) + 1), (saves + 1) // 2, max(1, saves - 1), saves})
    with ThreadPoolExecutor(os.cpu_count()) as pool:      # the run above, which gives the time, was alone
        record["crashes"] = dict(zip(points, pool.map(crash, points)))
    found = list(record["crashes"].values())
    record["verdict"] = "correct" if set(found) == {"correct"} else "see crashes"
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("loops", type=lambda p: Path(p).resolve())
    parser.add_argument("--versions", default="strict,static,running,locals")
    parser.add_argument("--only")
    parser.add_argument("--folder", type=lambda p: Path(p).resolve())
    parser.add_argument("--out", type=lambda p: Path(p).resolve())
    parser.add_argument("--worker", nargs=4)
    options = parser.parse_args()
    if options.worker:
        name, version, kill, folder = options.worker
        return worker(options.loops, name, version, int(kill), folder)
    for name in ("ORIGINAL_PYTHIA", "RUNNING"):
        if name in os.environ:
            os.environ[name] = str(Path(os.environ[name]).resolve())
    sys.path.insert(0, str(options.loops.parent))
    names = [options.only] if options.only else list(load(options.loops).LOOPS)
    records = []
    for name in names:
        with tempfile.TemporaryDirectory() as folder:
            runs = [call(options.loops, name, "none", folder) for _ in range(2)]
        if isinstance(runs[0], str) or runs[0]["result"] != runs[1]["result"]:
            print(f"{name}: can't be tested, the training itself "
                  + (f"fails: {runs[0]}" if isinstance(runs[0], str) else "gives two different results"))
            continue
        for version in options.versions.split(","):
            r = test(options.loops, name, version, runs[0]["result"], options.folder)
            records.append(r)
            counts = list(r.get("crashes", {}).values())
            print(f"{name:22} {version:9} saves {r.get('saves', '-'):>4}  bytes {r.get('bytes', '-'):>9}  "
                  f"ms per save {r.get('milliseconds', '-'):>7}  correct {counts.count('correct')} of {len(counts)}  "
                  + ("" if r["verdict"] == "correct" else r.get("detail") or
                     str({k: v for k, v in r.get("crashes", {}).items() if v != "correct"} or r["verdict"])), flush=True)
    if options.out:
        options.out.write_text(json.dumps(records, indent=1) + "\n")


if __name__ == "__main__":
    main()
