"""Run inside the experiment image with /lab mounted read-only and /out writable."""

import ast
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np
from instrument import generate_instrumented_file_text
from sklearn.datasets import load_diabetes

from recovery_worker import load_kernel


LAB = Path(__file__).resolve().parent
OUT = Path("/out")
EXPECTED = {"gradient": ["theta"], "momentum": ["theta", "velocity"]}


def synthetic(rows, features):
    rng = np.random.default_rng(17)
    design = np.column_stack((np.ones(rows), rng.normal(size=(rows, features))))
    truth = np.linspace(2.0, -1.5, features + 1)
    return design, design @ truth, truth


def kernels(model, root):
    directory = root / model
    directory.mkdir()
    paths = {"original": LAB / f"{model}.py"}
    for mode in ("analyze", "naive"):
        generated = generate_instrumented_file_text(mode, paths["original"], "run")
        path = directory / f"{mode}.py"
        path.write_text(generated)
        paths[mode] = path
        if mode == "analyze":
            commits = [n for n in ast.walk(ast.parse(generated)) if isinstance(n, ast.Call)
                       and isinstance(n.func, ast.Attribute) and n.func.attr == "commit"]
            assert len(commits) == 1
            assert [a.id for a in commits[0].args] == EXPECTED[model], generated
    return paths


def recovery(paths, root, design, target):
    updates = 12
    data = root / "inputs.npz"
    np.savez(data, design=design, target=target)
    reference = load_kernel(paths["original"])(design, target, updates, 0.15)
    records = []
    for mode in ("analyze", "naive"):
        # With STEP=1 a fuel exhaustion happens just before that commit writes.
        for interruptions in ((), (0,), (1,), (6,), (11,), (3, 8)):
            with tempfile.TemporaryDirectory(dir=root) as sandbox:
                resume_at = 0
                attempts = []
                for stop in (*interruptions, None):
                    fuel = updates + 1 if stop is None else stop - resume_at + 1
                    env = dict(os.environ, TMPDIR=sandbox, FUEL=str(fuel), STEP="1")
                    start = perf_counter()
                    result = subprocess.run(
                        [sys.executable, str(LAB / "recovery_worker.py"), str(paths[mode]),
                         str(data), str(updates)], cwd=sandbox, env=env,
                        text=True, capture_output=True, timeout=60,
                    )
                    elapsed = perf_counter() - start
                    assert result.returncode == (0 if stop is None else 42), result.stderr
                    observed = json.loads(result.stdout.strip().splitlines()[-1])
                    recovered = "Recovering from snapshot" in result.stderr
                    assert recovered == (resume_at > 0), result.stderr
                    end = updates if stop is None else stop + 1
                    assert observed["steps"] == list(range(resume_at, end)), observed
                    attempts.append({"resumed": recovered, "first_update": resume_at,
                                     "last_update_executed": end - 1,
                                     "worker_wall_seconds_including_startup_and_trace": elapsed})
                    if stop is None:
                        np.testing.assert_array_equal(observed["theta"], reference)
                    else:
                        assert observed["interrupted"]
                        resume_at = stop
                records.append({"mode": mode, "durable_updates_at_interruption": interruptions,
                                "attempts": attempts})
    return records


def measurements(paths, root):
    # Paired, single-threaded CPU runs. Numerical setup and imports precede timing.
    raw, summary = [], []
    updates = 12
    for rows, features in ((128, 8), (1024, 8), (8192, 8), (1024, 2), (1024, 32)):
        design, target, _ = synthetic(rows, features)
        runners = {mode: load_kernel(path) for mode, path in paths.items()}
        reference = runners["original"](design, target, updates, 0.15)
        modes = list(paths)
        for repeat in range(5):
            for mode in modes[repeat % 3:] + modes[:repeat % 3]:
                start = perf_counter()
                theta = runners[mode](design, target, updates, 0.15)
                elapsed = perf_counter() - start
                np.testing.assert_array_equal(theta, reference)
                sizes = []
                if mode != "original":
                    log = root / "results" / paths[mode].parent.name / f"{mode}.tsv"
                    sizes = [int(row.split()[1]) for row in log.read_text().splitlines()]
                    assert len(sizes) == updates
                raw.append(dict(rows=rows, features=features, mode=mode, repeat=repeat,
                                seconds=elapsed, checkpoint_bytes=sizes))
        for mode in modes:
            trials = [t for t in raw if (t["rows"], t["features"], t["mode"]) ==
                      (rows, features, mode)]
            sizes = [size for t in trials for size in t["checkpoint_bytes"]]
            summary.append(dict(rows=rows, features=features, mode=mode,
                                mean_bytes=mean(sizes) if sizes else None,
                                median_seconds=median(t["seconds"] for t in trials)))
    return {"trials": raw, "summary": summary}


def analysis_failure(path, operation):
    try:
        generate_instrumented_file_text("analyze", path, "run")
    except (AssertionError, NotImplementedError, ValueError, KeyError) as exc:
        return {"operation": operation, "ordinary_execution": "passed",
                "pythia_error": type(exc).__name__, "detail": str(exc)[:400],
                "notes": [n[:300] for n in getattr(exc, "__notes__", [])
                          if n.startswith(("At ", "From "))]}
    raise AssertionError(f"Probe unexpectedly passed analysis: {operation}")


def library_probes(root):
    path = root / "numpy_copy.py"
    path.write_text("import numpy as np\n\ndef run(x: np.ndarray) -> np.ndarray:\n"
                    "    for i in range(1):  # type: int\n"
                    "        x = np.copy(x)\n    return x\n")
    x = np.arange(3.0)
    actual = load_kernel(path)(x)
    np.testing.assert_array_equal(actual, x)
    assert not np.shares_memory(x, actual)
    copy_result = analysis_failure(path, "np.copy(x)")
    path = root / "sklearn_fit.py"
    path.write_text("import numpy as np\nfrom sklearn.linear_model import LinearRegression\n\n"
                    "def run(x: np.ndarray, y: np.ndarray) -> np.ndarray:\n"
                    "    for i in range(1):  # type: int\n"
                    "        model = LinearRegression()\n"
                    "        model.fit(x, y)\n    return model.predict(x)\n")
    predictions = load_kernel(path)(x.reshape(-1, 1), 3 * x + 2)
    np.testing.assert_allclose(predictions, 3 * x + 2)
    return [copy_result, analysis_failure(path, "LinearRegression().fit / predict")]


def main():
    report = {"upstream": "7105170f6c35fb14ce2ec9806160c1ecb4b1c102",
              "python": platform.python_version(),
              "packages": {p: version(p) for p in ("numpy", "scikit-learn", "networkx", "black")},
              "models": {}}
    design, target, truth = synthetic(256, 8)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        os.chdir(root)
        report["library_probes"] = library_probes(root)
        for model in EXPECTED:
            paths = kernels(model, root)
            run = load_kernel(paths["original"])
            theta = run(design, target, 500, 0.15)
            np.testing.assert_allclose(theta, truth, atol=1e-10, rtol=0)
            oracle = np.linalg.lstsq(design, target, rcond=None)[0]
            np.testing.assert_allclose(theta, oracle, atol=1e-10, rtol=0)
            x, y = load_diabetes(return_X_y=True)
            x = np.column_stack((np.ones(len(y)), x / x.std(axis=0)))
            fitted = run(x, y, 20000, 0.15)
            real_oracle = np.linalg.lstsq(x, y, rcond=None)[0]
            np.testing.assert_allclose(x @ fitted, x @ real_oracle, atol=1e-7, rtol=0)
            model_root = paths["analyze"].parent
            report["models"][model] = {
                "selected": EXPECTED[model], "synthetic_max_coefficient_error":
                float(np.max(np.abs(theta - oracle))), "diabetes_max_prediction_error":
                float(np.max(np.abs(x @ fitted - x @ real_oracle))),
                "recovery": recovery(paths, model_root, design, target),
                "diabetes_recovery": recovery(paths, model_root, x, y),
                "measurements": measurements(paths, root),
            }
            print(f"{model}: numerical, recovery, and scaling checks passed", flush=True)
            generated = OUT / "generated" / model
            generated.mkdir(parents=True, exist_ok=True)
            for mode in ("analyze", "naive"):
                shutil.copyfile(paths[mode], generated / paths[mode].name)
        os.chdir(LAB)
    OUT.mkdir(exist_ok=True)
    final = OUT / "results.json"
    pending = final.with_suffix(".tmp")
    pending.write_text(json.dumps(report, indent=2) + "\n")
    pending.replace(final)


if __name__ == "__main__":
    main()
