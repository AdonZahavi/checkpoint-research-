"""No checkpoints, Locals, the original Pythia and Pythia 2.0 on the largest size of each program.

Every checkpoint is written to disk. Crashes are SIGKILLs of a real process right after a
checkpoint. `crash` and `time` are separate commands because timing needs an otherwise idle machine.
"""
import argparse
import contextlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from models import PROGRAMS, ROOT, SEEDS, case, predict, score
from pythia2.choose import Settings

MODES = ("none", "locals", "pythia", "pythia2")
# Two controls that use the 2.0 file format without any probabilities.
CONTROLS = {"pythia2-all": Settings(rule="all"), "pythia2-every2": Settings(rule="exact", every=2)}
KINDS = {"locals": "naive", "pythia": "analyze"}


def largest(model):
    return "8192x8" if model in ("linear", "momentum") else "8192"


def program(model, mode, folder):
    from instrument import generate_instrumented_file_text
    from pythia2.transform import instrument

    source, _, weights = PROGRAMS[model]
    folder = Path(folder) / model
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / (mode + ".py")
    if mode == "none":
        text = (ROOT / source).read_text()
    elif mode.startswith("pythia2"):
        text = instrument(ROOT / source, weights)
    else:
        text = generate_instrumented_file_text(KINDS[mode], ROOT / source, "run")
    path.write_text(text)
    return path


def load(path):
    spec = importlib.util.spec_from_file_location("kernel", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.run


def as_tuple(result):
    return result if isinstance(result, tuple) else (result,)


def worker(path, mode, model, dataset, seed, kill):
    """Train once. With kill >= 0, die right after that checkpoint."""
    updates = 0
    if mode != "none":
        if mode == "pythia2":
            from pythia2 import persist
        else:
            from checkpoint import persist
        commit = persist.Loader.commit

        def watched(self, *values):
            nonlocal updates
            commit(self, *values)
            updates += 1
            if (self.index if mode == "pythia2" else self.i) == kill:
                os.kill(os.getpid(), signal.SIGKILL)
        persist.Loader.commit = watched
    result = load(path)(*case(model, dataset, seed)[0])
    np.savez("result.npz", *as_tuple(result))
    print(json.dumps(updates))


def crash_one(job):
    model, mode, seed, at, path, root = job
    dataset, steps = largest(model), PROGRAMS[model][1]
    with tempfile.TemporaryDirectory(dir=root) as folder:
        env = dict(os.environ, TMPDIR=folder, PYTHIA2_DIR=folder)
        env.pop("PYTHIA2", None)

        def go(kill):
            return subprocess.run([sys.executable, __file__, "worker", str(path), mode, model, dataset,
                                   str(seed), str(kill)], cwd=folder, env=env, capture_output=True, text=True)
        killed = go(at)
        assert killed.returncode == -signal.SIGKILL, killed.stderr
        done = go(-5)
        assert done.returncode == 0, done.stderr
        assert "ecover" in done.stderr
        updates = json.loads(done.stdout.splitlines()[-1])
        assert updates == steps - 1 - at
        with np.load(Path(folder) / "result.npz") as data:
            got = [data[k] for k in data.files]
    args, held, answers = case(model, dataset, seed)
    right = load(ROOT / PROGRAMS[model][0])(*args)
    same = all(np.array_equal(a, b) for a, b in zip(got, as_tuple(right), strict=True))
    wanted, found = (predict(model, r, held) for r in (right, tuple(got) if isinstance(right, tuple) else got[0]))
    return dict(model=model, mode=mode, seed=seed, crash_after=at, last=at == steps - 1, identical=same,
                score=score(model, wanted, answers), recovered_score=score(model, found, answers),
                prediction_change=float(np.max(np.abs(wanted - found))))


def crash(models, out, workers):
    with tempfile.TemporaryDirectory() as root:
        jobs = []
        for model in models:
            steps = PROGRAMS[model][1]
            # A quarter, half and three quarters of the way (never where 2.0 has just saved everything).
            points = [p + (p % 10 == 0) for p in (steps // 4, steps // 2, 3 * steps // 4)] + [steps - 1]
            for mode in MODES[1:]:
                path = program(model, mode, root)
                jobs += [(model, mode, seed, at, path, root) for seed in SEEDS for at in points]
        with ThreadPoolExecutor(workers) as pool:
            rows = list(pool.map(crash_one, jobs))
    out.write_text(json.dumps(rows, indent=1) + "\n")


def timing(models, out):
    rows = []
    with tempfile.TemporaryDirectory() as root, contextlib.chdir(root), \
            open(os.devnull, "w") as quiet, contextlib.redirect_stderr(quiet):
        os.environ["PYTHIA2_DIR"] = tempfile.tempdir = root
        from pythia2.persist import Loader
        modes = (*MODES, *CONTROLS)
        for model in models:
            runs = {mode: load(program(model, mode, root)) for mode in modes}
            steps = PROGRAMS[model][1]
            for seed in SEEDS:
                args, *_ = case(model, largest(model), seed)
                right = as_tuple(runs["none"](*args))
                for repeat in range(-1, len(modes)):  # the first round is a warm-up
                    turn = repeat % len(modes)
                    order = modes[turn:] + modes[:turn]
                    for mode in order if repeat % 2 else order[::-1]:
                        Loader.settings = CONTROLS.get(mode)
                        start = time.perf_counter()
                        result = runs[mode](*args)
                        seconds = time.perf_counter() - start
                        for a, b in zip(as_tuple(result), right, strict=True):
                            np.testing.assert_array_equal(a, b)
                        if mode == "none":
                            sizes = []
                        elif mode.startswith("pythia2"):
                            sizes = Loader.last_written
                        else:
                            log = Path("results") / model / (mode + ".tsv")
                            sizes = [int(line.split()[1]) for line in log.read_text().splitlines()]
                        assert len(sizes) == (0 if mode == "none" else steps)
                        if repeat >= 0:
                            rows.append(dict(model=model, mode=mode, seed=seed, repeat=repeat,
                                             seconds=seconds, bytes=sum(sizes), updates=steps))
    out.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        path, mode, model, dataset, seed, kill = sys.argv[2:]
        worker(path, mode, model, dataset, int(seed), int(kill))
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("command", choices=("crash", "time"))
        parser.add_argument("out", type=Path)
        parser.add_argument("--models", nargs="*", default=list(PROGRAMS))
        options = parser.parse_args()
        if options.command == "crash":
            crash(options.models, options.out.resolve(), os.cpu_count())
        else:
            timing(options.models, options.out.resolve())
