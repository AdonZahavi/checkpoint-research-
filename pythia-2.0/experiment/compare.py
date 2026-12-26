"""Compare the ways of choosing weights, for every program, dataset and seed.

Checkpoints are kept in memory in the real file format. The training run is recorded once,
because no rule changes training. For each rule we then crash after every checkpoint but the
last, rebuild the state from the records written so far, and measure how old it is. At six of
those crashes we also restart the real program and let it finish.

"Steps behind" is the age of a uniformly old copy with the same error: 2 means the recovered
weights are as far from the right ones as the weights of two steps earlier. An exact checkpoint
every k steps loses 0 to k-1 steps, so the two can be compared directly.
"""
import argparse
import ast
import importlib.util
import json
import os
import statistics
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from models import PROGRAMS, ROOT, SEEDS, case, datasets, predict, score
from pythia2 import persist
from pythia2.choose import Chooser, Settings
from pythia2.journal import full_record, partial_record, replay, split
from pythia2.transform import instrument

DRAWS = 3
CONFIGS = [dict(rule=rule, signal=signal, every=every)
           for every in (5, 10, 20)
           for rule, signal in (("chance", "latest"), ("fixed", "latest"), ("chance", "window"),
                                ("fixed", "window"), ("uniform", "window"), ("drift", "window"))]
CONFIGS += [dict(rule="chance", signal="latest", every=10, scale=s) for s in (0.001, 0.1)]


class MemoryStore:
    def __init__(self, records=()):
        self.records = list(records)

    def load(self):
        return split(b"".join(self.records))[0]

    def write(self, record, full):
        self.records = [record] if full else self.records + [record]

    def finish(self):
        pass


def execute(kernel, args, records=(), settings=Settings(rule="exact", every=10**9)):
    """Run the instrumented program, from the given checkpoint records if there are any."""
    seen, start = [], []
    store = MemoryStore(records)
    commit = persist.Loader.commit

    def watched(self, *values):
        commit(self, *values)
        if not records:
            named = dict(zip(self.names, values))
            seen.append((self.index, self.iterator.__reduce__(), self._flat([named[n] for n in self.weights]),
                         [self._flat([named[f[k]] for f in self.weights.values()]) for k in range(self.depth)],
                         [np.array(named[n], copy=True) for n in self.others],
                         [(n, named[n].shape) for n in self.weights]))

    def open_store(module, env):
        start.append(env)
        return store
    persist.Loader.open_store = staticmethod(open_store)
    persist.Loader.settings = settings
    persist.Loader.commit = watched
    try:
        return kernel(*args), seen, start[0]
    finally:
        persist.Loader.commit = commit


def steps_behind(recovered, trajectory, at, edges):
    size = np.empty(len(recovered))
    for left, right in zip(edges, edges[1:]):
        size[left:right] = np.sqrt(np.mean(trajectory[at][left:right] ** 2)) or 1
    error = np.linalg.norm((recovered - trajectory[at]) / size)
    near = 0.0
    for lag in range(1, at + 1):
        far = np.linalg.norm((trajectory[at - lag] - trajectory[at]) / size)
        if far >= error:
            return lag - 1 + (error - near) / (far - near) if far > near else float(lag - 1)
        near = far
    return float(at)


def one(task):
    model, dataset, seed = task
    sys.stderr = open(os.devnull, "w")  # one recovery notice per restart
    source, steps, weights = PROGRAMS[model]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / (model + ".py")
        path.write_text(instrument(ROOT / source, weights))
        spec = importlib.util.spec_from_file_location("kernel_" + model, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        original = {}
        exec((ROOT / source).read_text(), original)
        args, held, answers = case(model, dataset, seed)
        result, seen, env = execute(module.run, args)
        flat_result = result if isinstance(result, tuple) else (result,)
        plain = original["run"](*case(model, dataset, seed)[0])
        for a, b in zip(flat_result, plain if isinstance(plain, tuple) else (plain,), strict=True):
            np.testing.assert_array_equal(a, b, strict=True)
        prediction = predict(model, result, held)
        base_score = score(model, prediction, answers)

        # Iterators, rebuilt at the position each checkpoint had.
        def iterator(k):
            make, arguments, *state = seen[k][1]
            it = make(*arguments)
            if state and state[0] is not None:
                it.__setstate__(state[0])
            return it

        trajectory = [s[2] for s in seen]
        layout = seen[0][5]
        sizes = [int(np.prod(shape)) for _, shape in layout]
        edges = np.cumsum([0, *sizes])
        initial = np.concatenate([env[n].ravel() for n in weights])
        assert [n for n, _ in layout] == list(weights)
        full = [full_record(s[0], iterator(k), s[4], layout, s[2], s[3]) for k, s in enumerate(seen)]
        everything = sum(map(len, full))
        weight_bytes = trajectory[0].nbytes * (1 + len(seen[0][3]))
        # Not at multiples of 5, where every rule has just saved everything.
        finish = [int(round(c)) for c in np.linspace(1, steps - 2, 6)]
        finish = sorted({c if c % 5 else (c + 1 if c + 1 < steps - 1 else c - 1) for c in finish})
        # The DQN has 300 updates and large records: one crash in every 7.
        crashes = sorted({*range(1, steps - 1, 7), *finish}) if model == "dqn" else range(1, steps - 1)
        rows = []
        for config in CONFIGS:
            draws = DRAWS if config["rule"] in ("chance", "uniform") else 1
            for draw in range(draws):
                chooser = Chooser(Settings(seed=draw, **config), sizes)
                chooser.start(initial)
                written, partial_weights, partials, records = [], 0, 0, []
                behind, finals = [], []
                for k, s in enumerate(seen):
                    mask = None if k == steps - 1 else chooser.choose(k, s[2])
                    if mask is None:
                        records = [full[k]]
                    else:
                        records.append(partial_record(s[0], iterator(k), s[4], mask, s[2], s[3]))
                        partial_weights += int(mask.sum())
                        partials += 1
                    written.append(len(records[-1]))
                    if k in crashes:
                        index, it, others, _, state, _ = replay(split(b"".join(records))[0])
                        assert index == k and all(np.array_equal(a, b) for a, b in zip(others, s[4], strict=True))
                        behind.append(steps_behind(state[0], trajectory, k, edges))
                        if draw == 0 and k in finish:
                            ended, _, _ = execute(module.run, args, records)
                            end = ended if isinstance(ended, tuple) else (ended,)
                            named = dict(zip(returned((ROOT / source).read_text()), end))
                            after = np.concatenate([named[n].ravel() for n, _ in layout])
                            got = predict(model, ended, held)
                            finals.append(dict(crash=k, steps_behind=steps_behind(after, trajectory, steps - 1, edges),
                                               score_change=score(model, got, answers) - base_score,
                                               prediction_change=float(np.max(np.abs(got - prediction)))))
                total = sum(written)
                # The exact rival may not write more than this rule did (the last save is always full).
                k_match = next(k for k in range(1, steps + 1)
                               if sum(len(full[j]) for j in range(steps) if j % k == 0 or j == steps - 1) <= total
                               or k == steps)
                rows.append(dict(model=model, dataset=dataset, seed=seed, draw=draw, **{"scale": 0.01, **config},
                                 bytes=total, bytes_everything=everything, weight_bytes=weight_bytes,
                                 record_bytes=len(full[0]),
                                 saved_fraction=partial_weights / max(1, partials * len(initial)),
                                 behind_mean=statistics.mean(behind), behind_worst=max(behind),
                                 exact_every=k_match, exact_behind_mean=statistics.mean(c % k_match for c in crashes),
                                 exact_behind_worst=max(c % k_match for c in crashes),
                                 score=base_score, finals=finals))
        return rows


def returned(source):
    """The names in the program's return statement, in order."""
    run = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "run")
    value = run.body[-1].value
    return [n.id for n in (value.elts if isinstance(value, ast.Tuple) else [value])]


def rounded(value):
    if isinstance(value, float):
        return float(f"{value:.6g}")
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return {k: rounded(v) for k, v in value.items()} if isinstance(value, dict) else value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--models", nargs="*", default=list(PROGRAMS))
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    options = parser.parse_args()
    # Longest first, so the workers finish together.
    tasks = sorted(((m, d, s) for m in options.models for d in datasets(m) for s in SEEDS),
                   key=lambda t: (t[0] != "lora", t[1] != "8192", t[0] != "dqn"))
    with ProcessPoolExecutor(options.workers) as pool:
        rows = [row for part in pool.map(one, tasks) for row in part]
    options.out.write_text(json.dumps(rounded(rows)) + "\n")
    print(len(tasks), "training runs,", len(rows), "rule results,",
          sum(len(r["finals"]) for r in rows), "restarts finished")


if __name__ == "__main__":
    main()
