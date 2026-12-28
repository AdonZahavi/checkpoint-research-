"""Locals, the original Pythia and Pythia 2.0 without a minimum, on two networks in three sizes.

    three_ways.py train OUT JOB...   trainings, JOB is task/size/seed/method; several run at once
    three_ways.py cost OUT TASK SIZE time and bytes per update; needs an idle machine

Training: 6,000 updates, and the learning rate falls to zero. "2.0, no crash" is never interrupted.
Checkpoints do not change the training, so it is also the reference for the others. They are killed with
SIGKILL at the six crash points of settle.py and restarted from the files on disk.
"""
import ast
import contextlib
import importlib.util
import json
import os
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import cost
import tasks
from instrument import generate_instrumented_file_text
from pythia2 import blocks
from pythia2.choose import Settings
from pythia2.transform import generated, instrument
from settle import BATCH, STEPS, crash_points

TWO, REFERENCE = "Pythia 2.0", "2.0, no crash"
MODES = {"Locals": "naive", "Original Pythia": "analyze", TWO: None, REFERENCE: None}


def child(task, size, seed, method, crash, folder):
    """Train from the start or from the files in `folder`, until update `crash` (-1: until the end)."""
    from checkpoint import persist as original

    os.chdir(folder)
    tempfile.tempdir = os.environ["PYTHIA2_DIR"] = folder
    tasks.STEPS[task], tasks.HIDDEN[task] = STEPS, tasks.SIZES[size][task]
    path = tasks.source(task, True, folder)
    text = generate_instrumented_file_text(MODES[method], path, "run") if MODES[method] \
        else instrument(path, tasks.marks(task), runtime="blocks")
    names = generated(ast.parse(text), "run")[1]
    kernel = Path(folder) / "kernel.py"
    kernel.write_text(text)
    spec = importlib.util.spec_from_file_location("kernel", kernel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    args, loss, accuracy = tasks.load(task, seed)
    blocks.Loader.settings = Settings(rule="error", every=100, batch=BATCH[task])
    log = dict(first=None, curve=[])

    def watch(loader_class, position):
        commit = loader_class.commit

        def watched(self, *values):
            commit(self, *values)
            at = getattr(self, position)
            if log["first"] is None:
                log["first"] = at
            if at % 50 == 0:
                now = dict(zip(names, values))
                log["curve"].append([at, loss([now[n] for n in tasks.WEIGHTS[task]])])
            if position == "index":
                log["written"] = self.written
            if at == crash:
                Path("log.json").write_text(json.dumps(log))
                os.kill(os.getpid(), signal.SIGKILL)
        loader_class.commit = watched
    watch(original.Loader, "i")
    watch(blocks.Loader, "index")
    weights = module.run(*args)
    np.savez("final.npz", *weights)
    log.update(final_loss=loss(weights), final_accuracy=accuracy(weights))
    Path("log.json").write_text(json.dumps(log))


def one(job):
    task, size, seed, method = job.split("/")
    crashes = [] if method == REFERENCE else sorted(c for _, c in crash_points(int(seed)))
    logs = []
    with tempfile.TemporaryDirectory() as folder:
        for crash in (*crashes, -1):
            done = subprocess.run([sys.executable, __file__, "child", task, size, seed, method, str(crash), folder],
                                  stderr=subprocess.PIPE, stdout=subprocess.DEVNULL)
            if done.returncode != (0 if crash == -1 else -signal.SIGKILL):
                raise RuntimeError(done.stderr.decode()[-2000:])
            logs.append(json.loads((Path(folder) / "log.json").read_text()))
        with np.load(Path(folder) / "final.npz") as f:
            final = [f[k] for k in f.files]
    if [log["first"] for log in logs] != [0, *(c + 1 for c in crashes)]:
        raise RuntimeError("a restart did not continue right after the crash")
    print(job, logs[-1]["final_loss"], logs[-1]["final_accuracy"], flush=True)
    return dict(task=task, size=size, seed=int(seed), method=method, crashes=crashes,
                curve=[[k, round(v, 5)] for log in logs for k, v in log["curve"]],
                written=[n for log in logs for n in log.get("written", [])],
                final_loss=logs[-1]["final_loss"], final_accuracy=logs[-1]["final_accuracy"]), final


def train(out, *jobs):
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        parts = list(pool.map(one, jobs))
    key = lambda r: (r["task"], r["size"], r["seed"])
    whole = {key(r): w for r, w in parts if r["method"] == REFERENCE}
    for row, weights in parts:
        row["weights"] = int(sum(a.size for a in weights))
        row["different_weights"] = int(sum((a != b).sum() for a, b in zip(weights, whole[key(row)])))
    Path(out).write_text(json.dumps([r for r, _ in parts]) + "\n")


def measure(out, task, size):
    """The first 300 updates, without the first 100, in which 2.0 saves everything more often."""
    from checkpoint import persist as original

    out, rows, seen, skip = Path(out).resolve(), [], [], [1]
    base = original.Loader.commit

    def some(self, *values):
        if (self.i + 1) % skip[0]:
            self.i += 1
        else:
            base(self, *values)
    original.Loader.commit = some
    for module in (original, blocks):
        def timed(self, *values, commit=module.Loader.commit):
            commit(self, *values)
            seen.append(time.perf_counter())
        module.Loader.commit = timed
    tasks.STEPS[task], tasks.HIDDEN[task] = 302, tasks.SIZES[size][task]
    args, *_ = tasks.load(task, 11)
    blocks.Loader.settings = Settings(rule="error", every=100, batch=BATCH[task])
    with tempfile.TemporaryDirectory() as root, contextlib.chdir(root), \
            contextlib.redirect_stderr(open(os.devnull, "w")):
        tempfile.tempdir = os.environ["PYTHIA2_DIR"] = root
        table = {"No checkpoints": (None, "persist", 1), "Locals": ("naive", "persist", 1),
                 "Original Pythia": ("analyze", "persist", 1), "Original, every 10th": ("analyze", "persist", 10),
                 TWO: (blocks.Loader.settings, "blocks", 1)}
        runs = {name: cost.build(task, how, root, runtime) for name, (how, runtime, _) in table.items()}
        for repeat in range(3):
            for name in list(table)[repeat:] + list(table)[:repeat]:
                how, _, skip[0] = table[name]
                seen.clear()
                start = time.perf_counter()
                runs[name](*args)
                each = (seen[-2] - seen[99]) / (len(seen) - 101) if seen else (time.perf_counter() - start) / 302
                written = None
                if isinstance(how, str):
                    log = next(Path("results").glob(f"*/{task}_{how}.tsv")).read_text().splitlines()
                    written = statistics.mean(int(line.split()[1]) for line in log[1:-1])
                rows.append(dict(task=task, size=size, method=name, seconds=each, bytes_per_checkpoint=written))
    out.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    if what == "child":
        child(*rest[:2], int(rest[2]), rest[3], int(rest[4]), rest[5])
    else:
        {"train": train, "cost": measure}[what](*rest)
