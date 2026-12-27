"""Does Pythia 2.0 without a minimum write less as training converges, and does it still recover well?

Each run is trained once. While it trains, every rule decides what it would have saved. The program is
then restarted from the saved states and trained for 250 more updates on the same batches. There are
two crashes in each third of training: one at a random update and one just before a recalculation,
where the oldest copies are oldest.
"""
import argparse
import importlib.util
import json
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import tasks
from tasks import WEIGHTS, load, marks, source
from compare import MemoryStore, rounded
from recover import AFTER, EACH, Stop, observe
from pythia2.blocks import BLOCK, BlockChooser, ErrorChooser
from pythia2.choose import Settings
from pythia2.journal import full_record, replay, split
from pythia2.transform import instrument

STEPS = 6000
SEEDS = (11, 29, 47)
BATCH = {"digits": 128, "text": 256}
# name: (settings, weights per block, crash it?)
RULES = {
    "current": (dict(every=100), BLOCK, True),
    **{f"limit {n:g}": (dict(rule="error", every=100, limit=n), BLOCK, True) for n in (1e-4, 1e-5, 1e-6)},
    "limit 1e-05, single weights": (dict(rule="error", every=100, limit=1e-5), 1, True),
    "limit 1e-05, interval 1000": (dict(rule="error", every=1000, limit=1e-5), BLOCK, False),
}
WINDOW = 200


def crash_points(seed):
    rng = np.random.default_rng([seed, 6000])
    edges = np.linspace(200, STEPS - AFTER - 1, 4).astype(int)
    points = []
    for a, b in zip(edges, edges[1:]):
        points.append(("random", int(rng.choice([c for c in range(a, b) if c % 100 not in (0, 98, 99)]))))
        points.append(("before", int(rng.choice([c for c in range(a, b) if c % 100 == 99]))))
    return points


def one(job):
    task, decay, seed = job
    sys.stderr = open(os.devnull, "w")
    tasks.STEPS[task] = STEPS
    names = WEIGHTS[task]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "kernel.py"
        path.write_text(instrument(source(task, decay, folder), marks(task)))
        spec = importlib.util.spec_from_file_location("kernel", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    args, loss, accuracy = load(task, seed)
    kinds = {c: kind for kind, c in crash_points(seed)}
    curve, held, tracks, states = {}, {}, {}, {}

    def record(loader, values):
        k = loader.index
        arrays = [values[n] for n in names]
        layout = [(n, values[n].shape) for n in names]
        flat = [a.ravel() for a in arrays]
        if not tracks:
            for name, (rule, block, _) in RULES.items():
                kind = ErrorChooser if rule.get("rule") == "error" else BlockChooser
                chooser = kind(Settings(batch=BATCH[task], **rule), [a.size for a in arrays], block)
                chooser.start(np.split(loader.chooser.previous, np.cumsum([a.size for a in arrays])[:-1]))
                tracks[name] = dict(chooser=chooser, share=[])
        rows = np.stack([np.concatenate([values[p + n].ravel() for n in names]) for p in ("", "m_", "v_")])
        squares = [values["v_" + n].ravel() for n in names]
        for name, t in tracks.items():
            mask = t["chooser"].choose(k, flat, squares)
            if mask is None:
                t["rows"] = rows.copy()
                t["share"].append(1.0)
            else:
                mask = t["chooser"].spread(mask)
                np.copyto(t["rows"], rows, where=mask)
                t["share"].append(float(mask.mean()))
            if k in kinds and RULES[name][2]:
                states[name, k] = full_record(k, loader.iterator, [], layout, t["rows"][0], t["rows"][1:])
        if k % 50 == 0 or any(0 <= k - c <= AFTER and (k - c) % EACH == 0 for c in kinds):
            curve[k] = loss(arrays)
        if any(k - c == AFTER for c in kinds):
            held[k] = accuracy(arrays)
        if k == STEPS - 1:
            held["final"] = accuracy(arrays)
    observe(module.run, args, MemoryStore(), Settings(), record)

    restarts = []
    for (name, crash), state in states.items():
        layout, flat = replay(split(state)[0])[3:5]
        at, parts = 0, []
        for _, shape in layout:
            end = at + int(np.prod(shape))
            parts.append(flat[0, at:end].reshape(shape))
            at = end
        after, end_accuracy = {0: loss(parts)}, []

        def follow(loader, values):
            done = loader.index - crash
            arrays = [values[n] for n in names]
            if done % EACH == 0:
                after[done] = loss(arrays)
            if done == AFTER:
                end_accuracy.append(accuracy(arrays))
                raise Stop
        observe(module.run, args, MemoryStore([state]), Settings(), follow)
        restarts.append(dict(task=task, decay=decay, seed=seed, method=name, crash=crash, kind=kinds[crash],
                             after=[after[j] for j in range(0, AFTER + 1, EACH)],
                             uninterrupted=[curve[crash + j] for j in range(0, AFTER + 1, EACH)],
                             accuracy=end_accuracy[0], uninterrupted_accuracy=held[crash + AFTER]))
    return dict(task=task, decay=decay, seed=seed, curve=[[k, v] for k, v in sorted(curve.items())],
                final_accuracy=held["final"],
                share={n: np.reshape(t["share"], (-1, WINDOW)).mean(axis=1).tolist() for n, t in tracks.items()}
                ), restarts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    options = parser.parse_args()
    jobs = [(t, d, s) for s in SEEDS for t in ("text", "digits") for d in (False, True)]
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        parts = list(pool.map(one, jobs))
    options.out.write_text(json.dumps(rounded(dict(runs=[p[0] for p in parts],
                                                   restarts=[r for p in parts for r in p[1]]))) + "\n")


if __name__ == "__main__":
    main()
