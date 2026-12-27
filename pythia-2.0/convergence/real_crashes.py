"""One training, killed six times and restarted each time from the files on disk.

Compares the original Pythia at every update, the original at every 10th update, and 2.0 without a
minimum, with a training that is never killed. The process is ended with SIGKILL right after a commit,
at the crash points of settle.py. The learning rate falls to zero.
"""
import importlib.util
import json
import os
import signal
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import tasks
from instrument import generate_instrumented_file_text
from pythia2 import blocks
from pythia2.choose import Settings
from pythia2.transform import candidates, instrument
from recover import AFTER, EACH
from settle import BATCH, SEEDS, STEPS, crash_points

METHODS = {"no crash": None, "original, every update": 1, "original, every 10th update": 10, "2.0": "2.0"}


def child(task, seed, method, crash, folder):
    """Train from the start or from the files in `folder`, until update `crash` (-1: until the end)."""
    from checkpoint import persist as original

    os.chdir(folder)
    tempfile.tempdir = os.environ["PYTHIA2_DIR"] = folder
    tasks.STEPS[task] = STEPS
    path = tasks.source(task, True, folder)
    names = candidates(path)[0]
    how = METHODS[method]
    text = path.read_text() if how is None else instrument(path, tasks.marks(task), runtime="blocks") \
        if how == "2.0" else generate_instrumented_file_text("analyze", path, "run")
    kernel = Path(folder) / "kernel.py"
    kernel.write_text(text)
    spec = importlib.util.spec_from_file_location("kernel", kernel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    args, loss, accuracy = tasks.load(task, seed)
    blocks.Loader.settings = Settings(rule="error", every=100, batch=BATCH[task])
    log = dict(first=None, loss={}, accuracy=None)

    def watch(loader_class, position):
        commit = loader_class.commit

        def watched(self, *values):
            resumed = bool(getattr(self, "resumed", False))
            if log["first"] is None:
                log["first"] = getattr(self, position) + 1
                resumed = self.resumed = log["first"] > 0
            if how in (None, 1, "2.0") or (self.i + 1) % how == 0:
                commit(self, *values)
            else:
                self.i += 1
            at = getattr(self, position)
            done = at - log["first"] + 1
            if resumed and done <= AFTER:
                weights = [dict(zip(names, values))[n] for n in tasks.WEIGHTS[task]]
                if done % EACH == 0:
                    log["loss"][done] = loss(weights)
                if done == AFTER:
                    log["accuracy"] = accuracy(weights)
            if at == crash:
                Path("log.json").write_text(json.dumps(log))
                os.kill(os.getpid(), signal.SIGKILL)
        loader_class.commit = watched
    watch(original.Loader, "i")
    watch(blocks.Loader, "index")
    weights = module.run(*args)
    order = [weights[k] for k in range(len(weights))]
    np.savez("final.npz", *order)
    log.update(final_loss=loss(order), final_accuracy=accuracy(order))
    Path("log.json").write_text(json.dumps(log))


def one(job):
    task, seed, method = job
    crashes = [] if METHODS[method] is None else sorted(c for _, c in crash_points(seed))
    logs = []
    with tempfile.TemporaryDirectory() as folder:
        for crash in (*crashes, -1):
            done = subprocess.run([sys.executable, __file__, "child", task, str(seed), method, str(crash), folder],
                                  stderr=subprocess.PIPE, stdout=subprocess.DEVNULL)
            if done.returncode != (0 if crash == -1 else -signal.SIGKILL):
                raise RuntimeError(done.stderr.decode()[-2000:])
            logs.append(json.loads((Path(folder) / "log.json").read_text()))
        with np.load(Path(folder) / "final.npz") as f:
            final = [f[k] for k in f.files]
    repeated = [c + 1 - log["first"] for c, log in zip(crashes, logs[1:])]
    print(*job, repeated, logs[-1]["final_loss"], logs[-1]["final_accuracy"], flush=True)
    return dict(task=task, seed=seed, method=method, crashes=crashes, repeated=repeated,
                restarts=[dict(loss=log["loss"], accuracy=log["accuracy"]) for log in logs[1:]],
                final_loss=logs[-1]["final_loss"], final_accuracy=logs[-1]["final_accuracy"]), final


def main(out, chosen, seeds):
    jobs = [(t, s, m) for t in chosen for s in seeds for m in METHODS]
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        parts = list(pool.map(one, jobs))
    whole = {(r["task"], r["seed"]): w for r, w in parts if r["method"] == "no crash"}
    for row, weights in parts:
        pairs = list(zip(weights, whole[row["task"], row["seed"]]))
        row["different_weights"] = int(sum((a != b).sum() for a, b in pairs))
        row["weights"] = int(sum(a.size for a, _ in pairs))
    Path(out).write_text(json.dumps([r for r, _ in parts], indent=1) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "child":
        child(sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), sys.argv[6])
    else:
        words = sys.argv[2:]
        main(sys.argv[1], [w for w in words if not w.isdigit()] or ["digits", "text"],
             [int(w) for w in words if w.isdigit()] or SEEDS)
