"""After a crash, how much longer does each method need to reach the loss it would have reached?

A training run is recorded once. While it runs, each rule decides what it would have saved, and
the state a restart would load is kept at the crash points. The real generated program is then
restarted from that state and trained for 250 more updates on the same batches.

The original Pythia restores the exact state, so its curve is the uninterrupted one. An exact
checkpoint every k-th time restores an exact older state, so its curve is the same one, later.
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

from tasks import HERE, STEPS, WEIGHTS, load, marks
from compare import MemoryStore, rounded
from pythia2 import persist
from pythia2.blocks import BlockChooser
from pythia2.choose import Chooser, Settings
from pythia2.journal import full_record, replay, split
from pythia2.transform import instrument

SEEDS = (11, 29, 47, 61, 83)
GAPS = (1, 10)
RULES = {"probability": dict(rule="chance"), "largest change": dict(rule="drift", signal="window")}
AFTER, EACH = 250, 10


class Stop(Exception):
    pass


def crash_points(task, gap, seed):
    """Two crashes in each third of training, never right after everything was saved."""
    rng = np.random.default_rng([seed, gap])
    total = STEPS[task] - AFTER - 1
    points = []
    for low, high in ((30, 150), (total // 3, 2 * total // 3), (2 * total // 3, total)):
        choices = [c for c in range(low, high) if c % gap == 0 and (c // gap) % 10]
        points += [int(c) for c in rng.choice(choices, 2, replace=False)]
    return sorted(points)


def observe(kernel, args, store, settings, watch):
    """Run the generated program and call watch(loader, values) after every update."""
    commit = persist.Loader.commit
    persist.Loader.open_store = staticmethod(lambda module, env: store)
    persist.Loader.settings = settings

    def watched(self, *values):
        self.index += 1
        watch(self, dict(zip(self.names, values)))
    persist.Loader.commit = watched
    try:
        kernel(*args)
    except Stop:
        pass
    finally:
        persist.Loader.commit = commit


def one(job):
    task, seed = job
    sys.stderr = open(os.devnull, "w")
    names, steps = WEIGHTS[task], STEPS[task]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / (task + ".py")
        path.write_text(instrument(HERE / (task + ".py"), marks(task)))
        spec = importlib.util.spec_from_file_location("kernel", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    args, loss, accuracy = load(task, seed)
    points = {gap: crash_points(task, gap, seed) for gap in GAPS}
    curve, held, tracks, states = {}, {}, {}, {}

    def record(loader, values):
        k = loader.index
        arrays = [values[n] for n in names]
        layout = [(n, values[n].shape) for n in names]
        if not tracks:
            for gap in GAPS:
                for label, rule in RULES.items():
                    options = dict(rule)
                    kind = BlockChooser if options.pop("blocks", False) else Chooser
                    chooser = kind(Settings(gap=gap, **options), [a.size for a in arrays])
                    before = loader.chooser.previous
                    if kind is BlockChooser:
                        before = np.split(before, np.cumsum([a.size for a in arrays])[:-1])
                    chooser.start(before)
                    tracks[label, gap] = dict(chooser=chooser, bytes=0, full=0, file=0, peak=0, late=0)
        flat = None
        for (label, gap), t in tracks.items():
            if k % gap:
                continue
            if flat is None:
                flat = np.stack([loader._flat([values[p + n] for n in names]) for p in ("", "m_", "v_")])
            if isinstance(t["chooser"], BlockChooser):
                mask = t["chooser"].choose(k, [a.ravel() for a in arrays])
                mask = mask if mask is None else t["chooser"].spread(mask)
            else:
                mask = t["chooser"].choose(k, flat[0])
            whole = flat.nbytes + 700
            if mask is None:
                t["rows"] = flat.copy()
                size = whole
                t["file"] = 0  # a full save starts a new file
            else:
                np.copyto(t["rows"], flat, where=mask)
                size = 3 * 4 * int(mask.sum()) + mask.size // 8 + 90
            t["bytes"] += size
            t["file"] += size
            t["late"] += size / whole if k >= 2 * steps // 3 else 0
            t["peak"] = max(t["peak"], t["file"])
            t["full"] += whole
            if k in points[gap]:
                states[label, gap, k] = full_record(k, loader.iterator, [], layout, t["rows"][0], t["rows"][1:])
                states["exact", gap, k] = full_record(k, loader.iterator, [], layout, flat[0], flat[1:])
        if k % EACH == 0 or any(0 <= k - c <= AFTER and (k - c) % EACH == 0 for g in GAPS for c in points[g]):
            curve[k] = loss(arrays)
        if any(k - c == AFTER for g in GAPS for c in points[g]):
            held[k] = accuracy(arrays)
        if k == steps - 1:
            curve["final accuracy"] = accuracy(arrays)
    observe(module.run, args, MemoryStore(), Settings(), record)

    rows = []
    for (label, gap, crash), state in states.items():
        index, iterator, others, layout, flat, _ = replay(split(state)[0])
        if label == "exact":
            if gap != 1:
                continue
            # How far apart two runs drift when only the last digit differs.
            label = "rounding noise"
            flat = flat * (1 + 2e-7 * np.random.default_rng(crash).choice([-1, 1], flat.shape)).astype(np.float32)
            state = full_record(index, iterator, others, layout, flat[0], flat[1:])
        at, parts = 0, []
        for _, shape in layout:
            end = at + int(np.prod(shape))
            parts.append(flat[0, at:end].reshape(shape))
            at = end
        after = {0: loss(parts)}
        end_accuracy = []

        def follow(loader, values):
            done = loader.index - crash
            arrays = [values[n] for n in names]
            if done % EACH == 0:
                after[done] = loss(arrays)
            if done == AFTER:
                end_accuracy.append(accuracy(arrays))
                raise Stop
        observe(module.run, args, MemoryStore([state]), Settings(), follow)
        t = tracks.get((label, gap))
        rows.append(dict(task=task, seed=seed, method=label, gap=gap, crash=crash,
                         bytes_share=t["bytes"] / t["full"] if t else None,
                         last_third_share=t["late"] / len([k for k in range(2 * steps // 3, steps) if k % gap == 0]) if t else None,
                         largest_file=t["peak"] if t else None,
                         after=[after[j] for j in range(0, AFTER + 1, EACH)],
                         uninterrupted=[curve[crash + j] for j in range(0, AFTER + 1, EACH)],
                         accuracy=end_accuracy[0], uninterrupted_accuracy=held[crash + AFTER]))
    return dict(task=task, seed=seed, curve=[[k, v] for k, v in curve.items() if k != "final accuracy"],
                final_accuracy=curve["final accuracy"]), rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--tasks", nargs="*", default=list(WEIGHTS))
    parser.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    options = parser.parse_args()
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        parts = list(pool.map(one, [(t, s) for s in options.seeds for t in options.tasks]))
    options.out.write_text(json.dumps(rounded(dict(runs=[p[0] for p in parts],
                                                   restarts=[r for p in parts for r in p[1]]))) + "\n")


if __name__ == "__main__":
    main()
