"""Hard kills placed where real work is still pending (the audit's sections 3 and "Target real work").

Or's schedule kills before step steps//2. For the trees that step is after the tree is complete
(idle updates); for DQN it misses the memory overwrite. Here we pick the kill points from what the
run actually does, kill the process (SIGKILL) right before that update, restart, and require
(a) the restart re-runs exactly the updates from the kill point on and
(b) the returned model is byte-for-byte the uninterrupted one, and so are its predictions.

Trees: the active updates are found by tracing the original run (an update is active while the
stack of waiting nodes is not empty). Kill before updates 1, 2, active//2, active-1, active and
active+1, on dataset 2048 and the real data, seed 11, plus a root-only tree (one class).
DQN: memory capacity 256, seeds 11 and 29, kill before updates 24, 25, 26 (target copy every 25),
149-151, 199-201, 255-257 (the memory starts overwriting at 256) and 299.

The kill points found this way must be exactly the ones listed under "targeted_kills" in
tools/expected_cases.json. The script exits with an error unless exactly those kills ran, each
once, and every one passed.

Usage (inside the pinned image): python tools/targeted_kills.py <out.json> <label>"""
import json
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

LAB = Path("/repo/model-lab")
sys.path.insert(0, str(LAB))
sys.path.insert(0, "/repo/tools")
from expected import EXPECTED, exactly_once  # noqa: E402

PLAN = EXPECTED["targeted_kills"]


def active_updates(source, args, steps):
    """Number of updates that pop a waiting node (the rest do nothing)."""
    from recovery_worker import load_kernel
    from strict_last import loop_of
    run = load_kernel(source)
    first = loop_of(source).body[0].lineno
    active = []

    def trace(frame, event, arg):
        if frame.f_code is run.__code__:
            if event == "line" and frame.f_lineno == first:
                active.append(frame.f_locals["top"] > 0)
            return trace
        return None

    sys.settrace(trace)
    try:
        run(*args)
    finally:
        sys.settrace(None)
    assert len(active) == steps, f"traced {len(active)} updates, expected one per step ({steps})"
    assert all(active[:sum(active)]) and not any(active[sum(active):]), "active updates are not a prefix"
    return sum(active)


def same_bytes(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return bool(a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes())


def kill_and_restart(kernel, args, kill_before, steps):
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        np.savez(folder / "inputs.npz", *args)
        env = dict(os.environ, TMPDIR=str(folder), STEP="1", FUEL=str(steps + 2))
        command = [sys.executable, str(LAB / "worker.py"), str(kernel), str(folder / "inputs.npz"), str(folder)]
        first = subprocess.run(command, cwd=folder, capture_output=True, text=True, timeout=900,
                               env=dict(env, BENCH_KILL_BEFORE_STEP=str(kill_before)))
        assert first.returncode == -signal.SIGKILL, first.stderr[-1500:]
        second = subprocess.run(command, cwd=folder, capture_output=True, text=True, timeout=900, env=env)
        assert second.returncode == 0, second.stderr[-1500:]
        status = json.loads(second.stdout.splitlines()[-1])
        recovered = "Recovering from snapshot" in second.stderr
        with np.load(folder / "state.npz") as state:
            loaded = [state[k] for k in state.files]
    return status["steps"], status["container"], recovered, loaded


def main(out, label):
    import bench
    from cases import make_case, probabilities
    from instrument import generate_instrumented_file_text
    from recovery_worker import load_kernel
    report = dict(label=label, records=[])
    plans, planned, plan_problems = [], [], []
    for model in PLAN["tree_programs"]:
        for expected_plan in PLAN["tree_plans"]:
            dataset, seed = expected_plan["dataset"], expected_plan["seed"]
            args, xt, _ = make_case(model, "2048" if dataset == "root-only" else dataset, seed, bench.STEPS[model])
            if dataset == "root-only":
                args = (args[0], np.zeros_like(args[1])) + tuple(args[2:])
            active = active_updates(LAB / (model + ".py"), args, bench.STEPS[model])
            points = sorted({k for k in (1, 2, active // 2, active - 1, active, active + 1)
                             if 0 < k < bench.STEPS[model]})
            if active != expected_plan["active_updates"] or points != expected_plan["kill_before"]:
                plan_problems.append(f"{model} {dataset}: {active} active updates and kills {points}, "
                                     f"expected {expected_plan['active_updates']} and {expected_plan['kill_before']}")
            plans.append((model, dataset, seed, args, xt, expected_plan["kill_before"], PLAN["tree_modes"],
                          dict(active_updates=active)))
    for expected_plan in PLAN["dqn_plans"]:
        args, xt, _ = make_case("dqn", expected_plan["dataset"], expected_plan["seed"], bench.STEPS["dqn"])
        plans.append(("dqn", expected_plan["dataset"], expected_plan["seed"], args, xt, expected_plan["kill_before"],
                      PLAN["dqn_modes"], dict(capacity=int(expected_plan["dataset"]))))
    for model, dataset, seed, _, _, points, modes, _ in plans:
        planned += [(model, dataset, seed, mode, point) for mode in modes for point in points]
    if plan_problems or len(planned) != PLAN["total"]:
        sys.exit(f"NOT AS EXPECTED: the plan is not the expected one: {plan_problems}; "
                 f"{len(planned)} kills planned, expected {PLAN['total']}")
    with tempfile.TemporaryDirectory() as generated:
        for model, dataset, seed, args, xt, points, modes, extra in plans:
            steps = bench.STEPS[model]
            expected = load_kernel(LAB / (model + ".py"))(*args)
            for mode in modes:
                kernel = Path(generated) / model / (mode + ".py")
                kernel.parent.mkdir(exist_ok=True)
                if mode == "ideal":
                    kernel.write_text((LAB / "ideal" / (model + ".py")).read_text())
                else:
                    kernel.write_text(generate_instrumented_file_text(mode, LAB / (model + ".py"), "run"))
                for point in points:
                    reran, container, recovered, loaded = kill_and_restart(kernel, args, point, steps)
                    parts = [same_bytes(a, b) for a, b in zip(loaded, expected)]
                    same_structure = container == type(expected).__name__ and len(loaded) == len(expected)
                    record = dict(model=model, dataset=dataset, seed=seed, mode=mode, kill_before=point,
                                  **extra, recovered=recovered, reran_from=reran[0] if reran else None,
                                  reran_count=len(reran), container_same=container == type(expected).__name__,
                                  parts_equal=parts,
                                  predictions_equal=same_structure and same_bytes(
                                      probabilities(model, type(expected)(loaded), xt),
                                      probabilities(model, expected, xt)))
                    record["passed"] = bool(recovered and reran == list(range(point, steps))
                                            and same_structure and all(parts)
                                            and record["predictions_equal"])
                    report["records"].append(record)
                    print(model, dataset, seed, mode, "kill before", point, extra,
                          "PASS" if record["passed"] else "FAIL", flush=True)
    passed = sum(r["passed"] for r in report["records"])
    report["summary"] = f"{passed} of {len(report['records'])} targeted kills passed"
    print(report["summary"])
    message = exactly_once([(r["model"], r["dataset"], r["seed"], r["mode"], r["kill_before"])
                            for r in report["records"]], planned, "kills")
    report["as_expected"] = message is None and passed == len(report["records"]) == PLAN["total"]
    Path(out).write_text(json.dumps(report, indent=2) + "\n")
    if not report["as_expected"]:
        sys.exit(f"NOT AS EXPECTED: {passed} passed, {len(report['records'])} run, {PLAN['total']} expected; {message}")


if __name__ == "__main__":
    main(*sys.argv[1:])
