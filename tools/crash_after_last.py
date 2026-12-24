"""Crash right after the LAST save, restart, and compare with an uninterrupted run.
Or's protocol crashes before a step, so this window (after the last save, before `run` returns)
is not covered by it. Usage: python tools/crash_after_last.py als logistic ...
Writes /out/<model>-after-last.json. Dataset 2048, seed 11, Pythia ("analyze") and Locals ("naive")."""
import json, os, signal, subprocess, sys, tempfile
from pathlib import Path
import numpy as np

LAB = Path("/repo/model-lab")


def child(kernel, inputs, folder, steps):
    """First attempt: run the generated file and kill the process when the last commit returns."""
    from checkpoint import persist
    from recovery_worker import load_kernel
    run = load_kernel(Path(kernel))
    with np.load(inputs) as data:
        args = [a.item() if a.ndim == 0 else a for a in (data[k] for k in data.files)]
    seen = [0]

    def trace(frame, event, arg):
        if frame.f_code is persist.Loader.commit.__code__:
            if event == "return":
                seen[0] += 1
                if seen[0] == int(steps):
                    os.kill(os.getpid(), signal.SIGKILL)
            return trace
        return None

    sys.settrace(trace)
    run(*args)


def main(models):
    sys.path.insert(0, str(LAB))
    import bench
    from cases import make_case, probabilities
    from recovery_worker import load_kernel
    for model in models:
        steps = bench.STEPS[model]
        paths, selected = bench.generate(model)
        args, xt, _ = make_case(model, "2048", 11, steps)
        expected = load_kernel(paths["original"])(*args)
        records = {}
        with tempfile.TemporaryDirectory() as root:
            inputs = Path(root) / "inputs.npz"
            np.savez(inputs, *args)
            for mode in ("analyze", "naive"):
                with tempfile.TemporaryDirectory(dir=root) as folder:
                    env = dict(os.environ, TMPDIR=folder, FUEL=str(steps + 1), STEP="1")
                    first = subprocess.run([sys.executable, __file__, "--child", str(paths[mode]),
                                            str(inputs), folder, str(steps)], cwd=folder, env=env,
                                           capture_output=True, text=True, timeout=300)
                    assert first.returncode == -signal.SIGKILL, first.stderr
                    second = subprocess.run([sys.executable, str(LAB / "worker.py"), str(paths[mode]),
                                             str(inputs), folder], cwd=folder, env=env,
                                            capture_output=True, text=True, timeout=300)
                    assert second.returncode == 0, second.stderr
                    assert "Recovering from snapshot" in second.stderr
                    response = json.loads(second.stdout.splitlines()[-1])
                    with np.load(Path(folder) / "state.npz") as state:
                        loaded = [state[k] for k in state.files]
                    same = [bool(a.shape == b.shape and np.array_equal(a, b)) for a, b in zip(loaded, expected)]
                    records[mode] = dict(saved=selected[mode], steps_rerun=response["steps"],
                                         result_parts_equal=same, exact=all(same))
        print(model, {m: (r["exact"], r["result_parts_equal"]) for m, r in records.items()}, flush=True)
        bench.write_json(Path("/out") / (model + "-after-last.json"),
                         dict(model=model, dataset="2048", seed=11, records=records))


if __name__ == "__main__":
    if sys.argv[1] == "--child":
        child(*sys.argv[2:])
    else:
        main(sys.argv[1:])
