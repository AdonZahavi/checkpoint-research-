"""Benchmark original, generated selective, and generated naïve Python in the same image."""
import ast
import contextlib
import hashlib
import importlib.metadata
import itertools
import json
import os
from pathlib import Path
import platform
import random
import signal
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np
from instrument import generate_instrumented_file_text

from cases import make_case, probabilities, quality
from recovery_worker import load_kernel
from boundary_checks import check_helpers


LAB = Path(__file__).resolve().parent
OUT = Path("/out")
SEEDS = (11, 29, 47)
DATASETS = ("256", "2048", "8192", "real")
STEPS = {"forest": 20, "gmm": 15, "mlp": 35, "tree": 127, "tree_routed": 127, "bayes": 32,
         "logistic": 35, "poly": 35, "als": 15, "hmm": 15, "lora": 35, "dqn": 300}
# Run only some models: BENCH_MODELS=tree (default: all). Committed results of the others stay as they are.
if os.environ.get("BENCH_MODELS"):
    STEPS = {m: STEPS[m] for m in os.environ["BENCH_MODELS"].split(",")}
MODES = ("original", "analyze", "naive")


def modes_for(model):
    """A model with a hand-written checkpoint in ideal/<model>.py gets a fourth mode, "ideal".
    Then all 24 run orders are used (24 repeats) instead of 6; other models are unchanged."""
    return MODES + ("ideal",) if (LAB / "ideal" / (model + ".py")).exists() else MODES


def write_json(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def generate(model):
    directory = OUT / "generated" / model
    directory.mkdir(parents=True, exist_ok=True)
    paths = {"original": LAB / (model + ".py")}
    selected = {}
    for mode in modes_for(model)[1:]:
        if mode == "ideal":
            # Same folder as the generated files, so persist.Loader logs to results/<model>/ideal.tsv.
            paths[mode] = directory / "ideal.py"
            paths[mode].write_text((LAB / "ideal" / (model + ".py")).read_text())
            continue
        code = generate_instrumented_file_text(mode, paths["original"], "run")
        paths[mode] = directory / (mode + ".py")
        paths[mode].write_text(code)
        commits = [n for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Call)
                   and isinstance(n.func, ast.Attribute) and n.func.attr == "commit"]
        assert len(commits) == 1
        selected[mode] = [a.id for a in commits[0].args]
    return paths, selected


def check_state(actual, expected):
    assert type(actual) is type(expected) and len(actual) == len(expected)
    for left, right in zip(actual, expected):
        np.testing.assert_array_equal(left, right, strict=True)


def timings(model, paths, steps):
    runners = {mode: load_kernel(path) for mode, path in paths.items()}
    trials = []
    accuracies = []
    modes = modes_for(model)
    orders = list(itertools.permutations(modes))
    for dataset in DATASETS:
        for seed in SEEDS:
            args, xt, yt = make_case(model, dataset, seed, steps)
            accuracies.append(dict(dataset=dataset, seed=seed,
                                   **quality(model, runners["original"], args, xt, yt, seed)))
            reference = runners["original"](*args)
            ref_pred = probabilities(model, reference, xt)
            # One untimed warmup per mode. Balance all six run orders within each pair.
            for mode in modes:
                check_state(runners[mode](*args), reference)
            schedule = orders.copy()
            random.Random(seed).shuffle(schedule)
            for repeat, order in enumerate(schedule):
                for mode in order:
                    start = time.perf_counter()
                    state = runners[mode](*args)
                    elapsed = time.perf_counter() - start
                    check_state(state, reference)
                    np.testing.assert_array_equal(probabilities(model, state, xt), ref_pred)
                    sizes = []
                    if mode != "original":
                        log = Path("results") / model / (mode + ".tsv")
                        sizes = [int(s.split()[1]) for s in log.read_text().splitlines()]
                        assert len(sizes) == steps
                    # DQN has no training rows: its size is the replay-memory capacity (args[3]).
                    trials.append(dict(dataset=dataset, seed=seed, repeat=repeat, mode=mode,
                                       train_rows=None if model == "dqn" else len(args[0]),
                                       memory_capacity=args[3] if model == "dqn" else None,
                                       seconds=elapsed, bytes=sizes))
    return trials, accuracies


def recovery(model, paths, steps, root, abrupt=False, datasets=None, seeds=None, schedules=None):
    """The defaults are Or's protocol; tools/crash_every_step.py passes other crash points."""
    records = []
    datasets = datasets or (("real",) if abrupt else ("2048", "real"))
    seeds = seeds or (SEEDS[:1] if abrupt else SEEDS)
    schedules = schedules or (((steps//2,),) if abrupt else ((0,), (steps//2,), (steps-1,), (2, steps//2)))
    for dataset in datasets:
        for seed in seeds:
            args, xt, _ = make_case(model, dataset, seed, steps)
            expected = load_kernel(paths["original"])(*args)
            ref_predictions = probabilities(model, expected, xt)
            inputs = root / "inputs.npz"
            np.savez(inputs, *args)
            for mode in modes_for(model)[1:]:
                for stops in schedules:
                    with tempfile.TemporaryDirectory(dir=root) as folder:
                        start_at = 0
                        attempts = []
                        for stop in (*stops, None):
                            fuel = steps + 1 if stop is None else stop - start_at + 1
                            env = dict(os.environ, TMPDIR=folder, FUEL=str(fuel), STEP="1")
                            if abrupt and stop is not None:
                                env.update(BENCH_KILL_BEFORE_STEP=str(stop), FUEL=str(steps+1))
                            command = [sys.executable, str(LAB/"worker.py"), str(paths[mode]),
                                       str(inputs), folder]
                            start = time.perf_counter()
                            result = subprocess.run(command, cwd=folder, env=env, text=True,
                                                    capture_output=True, timeout=120)
                            seconds = time.perf_counter() - start
                            if abrupt and stop is not None:
                                assert result.returncode == -signal.SIGKILL, result.stderr
                                cache, = Path(folder).glob("pythia-*/store.pickle")
                                attempts.append(dict(killed_before=stop, saved_bytes=cache.stat().st_size))
                                start_at = stop
                                continue
                            assert result.returncode == (0 if stop is None else 42), result.stderr
                            restored = "Recovering from snapshot" in result.stderr
                            assert restored == (start_at > 0), result.stderr
                            response = json.loads(result.stdout.splitlines()[-1])
                            if stop is None:
                                assert response["container"] == type(expected).__name__
                                observed = response["steps"]
                            else:
                                observed = response
                            end = steps if stop is None else stop+1
                            assert observed == list(range(start_at, end)), observed
                            attempts.append(dict(first=observed[0], last=observed[-1],
                                                 restored=restored, seconds=seconds))
                            if stop is None:
                                with np.load(Path(folder)/"state.npz") as state:
                                    loaded = type(expected)(state[k] for k in state.files)
                                check_state(loaded, expected)
                                np.testing.assert_array_equal(probabilities(model, loaded, xt),
                                                              ref_predictions)
                            else:
                                start_at = stop
                        records.append(dict(dataset=dataset, seed=seed, mode=mode,
                                            durable_updates_at_interrupt=stops, attempts=attempts))
    return records


def summarize(trials):
    summary = []
    # "original" first; trials are in shuffled run order, so take the order from here.
    modes = tuple(m for m in (*MODES, "ideal") if any(t["mode"] == m for t in trials))
    repeats = 1 + max(t["repeat"] for t in trials)
    for dataset in DATASETS:
        rows = [t for t in trials if t["dataset"] == dataset]
        groups = {mode: [t for t in rows if t["mode"] == mode] for mode in modes}
        med_ms = {mode: 1000*statistics.median(t["seconds"] for t in group)
                  for mode, group in groups.items()}
        means = {mode: statistics.mean(statistics.mean(t["bytes"]) for t in groups[mode])
                 for mode in modes[1:]}
        paired = {(t["seed"], t["repeat"], t["mode"]): t["seconds"] for t in rows}
        ratios = [paired[s,r,"analyze"]/paired[s,r,"naive"] for s in SEEDS for r in range(repeats)]
        summary.append(dict(dataset=dataset, train_rows=rows[0]["train_rows"],
                            memory_capacity=rows[0].get("memory_capacity"), median_ms=med_ms,
                            mean_bytes=means, paired_time_ratio_median=statistics.median(ratios),
                            paired_time_ratio_quartiles=np.quantile(ratios,[0.25,0.75]).tolist()))
    return summary


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def provenance(paths):
    """Fingerprints that bind these measurements to the exact code that ran."""
    import pythia
    package = Path(pythia.__file__).parent
    return dict(programs={mode: sha256(path) for mode, path in paths.items()},
                pythia_package=str(package),
                pythia_files={name: sha256(package / name) for name in ("analysis.py", "ast_transform.py")},
                image_id=os.environ.get("IMAGE_ID", "not given"),
                source_commit=os.environ.get("SOURCE_COMMIT", "not given"))


def main():
    OUT.mkdir(exist_ok=True)
    write_json(OUT / "helper-checks.json", check_helpers())
    for model, steps in STEPS.items():
        paths, selected = generate(model)
        print(model, selected, flush=True)
        with tempfile.TemporaryDirectory() as temp, contextlib.chdir(temp):
            root = Path(temp)
            with open(os.devnull, "w") as quiet, contextlib.redirect_stderr(quiet):
                trials, accuracies = timings(model, paths, steps)
            print(model, "timing and numerical controls passed", flush=True)
            records = recovery(model, paths, steps, root)
            print(model, len(records), "fresh-process recovery scenarios passed", flush=True)
            write_json(OUT/(model+"-kill.json"), recovery(model, paths, steps, root, abrupt=True))
        summary = summarize(trials)
        write_json(OUT/(model+".json"), dict(model=model, steps=steps, selected=selected,
                   summary=summary, quality=accuracies, recovery=records, trials=trials,
                   python=platform.python_version(), packages={p:importlib.metadata.version(p)
                   for p in ("numpy","scipy","scikit-learn")}, pythia="7105170f6c35fb14ce2ec9806160c1ecb4b1c102",
                   provenance=provenance(paths)))


if __name__ == "__main__":
    main()
