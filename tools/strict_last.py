"""Strict test of a crash right after the LAST successful save (replaces crash_after_last.py).
check() can also kill right after an earlier save (kill_before); pythia-fixes/fix_tests.py uses that.

Why: a saved iterator can already be exhausted. Restarting from the last save must then run zero
more updates and still return the same model as an uninterrupted run.

How (one program, one mode):
  1. Run the instrumented program in a child process. Kill it (SIGKILL) on the *normal* entry to
     persist.Loader.__exit__, i.e. after the last commit returned and before the snapshot is
     deleted. The kill only happens if no exception is in flight, every update ran once, and the
     snapshot file exists.
  2. Open the snapshot: it must hold index steps-1 and an exhausted iterator; its size must equal
     the last line of the size log.
  3. Restart a fresh child. It must load exactly that snapshot and enter the loop body zero times.
  4. Compare with an uninterrupted run of the original program: same container type, same number
     of parts, and for every part the same shape, dtype and raw bytes; then the same predictions
     (cases.probabilities) on held-out data, also byte for byte.

Every record has two separate answers:
  restart_as_planned  steps 1-3 happened exactly as described (a valid test);
  result_same         step 4 found no difference.
The instrumented files are generated here by whichever Pythia is first on PYTHONPATH, so the
same script tests the pinned Pythia and the patched copy. The hand-written "ideal" files of the
programs listed under "hand_packed" in tools/expected_cases.json are tested too.

The script exits with an error unless (a) exactly the planned cases ran, each once, (b) EVERY
restart ran as planned, also for the cases that are expected to give a wrong result, and (c) the
set of cases with a different result is exactly the one in tools/expected_cases.json (with the
pinned Pythia: ALS in Pythia mode; with the patched copy: none).

Usage (inside the pinned image): python tools/strict_last.py <out.json> <baseline|fixed> [models]
Built after the strict test that the external audit of 2026-12-24 wrote."""
import ast
import json
import os
import pickle
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from expected import EXPECTED, exactly_once, modes_of  # noqa: E402

LAB = Path("/repo/model-lab")
MODELS = tuple(EXPECTED["programs"])
KILLED = -signal.SIGKILL


def loop_of(path):
    function = next(n for n in ast.parse(Path(path).read_text(), type_comments=True).body
                    if isinstance(n, ast.FunctionDef) and n.name == "run")
    loop, = [n for n in ast.walk(function) if isinstance(n, ast.For) and n.type_comment]
    return loop


def child(kernel, phase, steps, kill_before):
    """phase "stop": kill at the planned point. Any other phase ("resume", "plain"): no kill."""
    from checkpoint import persist
    from recovery_worker import load_kernel
    steps, kill_before = int(steps), int(kill_before)
    run = load_kernel(Path(kernel))
    with np.load("inputs.npz") as data:
        args = [a.item() if a.ndim == 0 else a for a in (data[k] for k in data.files)]
    loop = loop_of(kernel)
    first_line, counter = loop.body[0].lineno, loop.target.id
    executed, loads = [], []

    def trace(frame, event, arg):
        code = frame.f_code
        if code is run.__code__:
            # A comprehension on that line fires several line events: count each update once.
            if (event == "line" and frame.f_lineno == first_line
                    and (not executed or executed[-1] != frame.f_locals[counter])):
                if (phase == "stop" and frame.f_locals[counter] == kill_before
                        and executed == list(range(kill_before)) and not loads):
                    os.kill(os.getpid(), signal.SIGKILL)   # before update kill_before, after its save
                executed.append(frame.f_locals[counter])
            return trace
        if event == "call" and code is persist.Loader.move.__code__:
            loads.append(frame.f_locals["self"].i)
        if event == "call" and code is persist.Loader.__exit__.__code__ and phase == "stop" and kill_before < 0:
            loader = frame.f_locals["self"]
            if (frame.f_locals["exc_type"] is None and loader.i == steps - 1
                    and executed == list(range(steps)) and not loads and loader.filename.is_file()):
                os.kill(os.getpid(), signal.SIGKILL)       # after the last save, before cleanup
        return None

    sys.settrace(trace)
    try:
        result = run(*args)
    finally:
        sys.settrace(None)
    np.savez("result.npz", *[np.asarray(part) for part in parts_of(result)])
    print(json.dumps(dict(phase=phase, container=type(result).__name__, loaded=loads,
                          iterations=executed)))


def parts_of(result):
    """A result is a tuple or list of arrays, or one array or number."""
    return result if isinstance(result, (tuple, list)) else (result,)


def same_bytes(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return bool(a.shape == b.shape and a.dtype == b.dtype
                and a.tobytes(order="C") == b.tobytes(order="C"))


def invoke(kernel, folder, phase, steps, kill_before):
    env = dict(os.environ, TMPDIR=str(folder), STEP="1", FUEL=str(steps + 2))
    return subprocess.run([sys.executable, __file__, "--child", str(kernel), phase, str(steps), str(kill_before)],
                          cwd=folder, env=env, capture_output=True, text=True, timeout=900)


def normal_run(kernel, args, steps, expected):
    """Run an instrumented program in a fresh process with NO interruption and compare its result
    with `expected`. result is "same", "different" or "crashed: <exception type>"."""
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        np.savez(folder / "inputs.npz", *args)
        done = invoke(kernel, folder, "plain", steps, -1)
        if done.returncode != 0:
            last = (done.stderr.strip().splitlines() or ["no message"])[-1]
            return dict(result="crashed: " + last.split(":")[0].strip(), message=last[:200],
                        exit_code=done.returncode)
        status = json.loads(done.stdout.splitlines()[-1])
        with np.load(folder / "result.npz") as data:
            actual = [data[k] for k in data.files]
        logs = list(folder.glob("results/*/*.tsv"))
        saves = len(logs[0].read_text().splitlines()) if len(logs) == 1 else None
    parts = parts_of(expected)
    same = (status["container"] == type(expected).__name__ and len(actual) == len(parts)
            and all(same_bytes(a, b) for a, b in zip(actual, parts)))
    return dict(result="same" if same else "different", saves=saves, updates=len(status["iterations"]),
                loaded=status["loaded"], exit_code=0)


def check(model, mode, kernel, args, xt, steps, expected, predict=None, kill_before=None):
    """kill_before=None: kill right after the last save. kill_before=k (1..steps-1): kill right
    before update k, i.e. after the save that follows update k-1.
    predict=False: there are no predictions to compare (small test programs)."""
    if predict is None:
        from cases import probabilities
        predict = lambda state: probabilities(model, state, xt)
    final = kill_before is None
    saved_at = steps - 1 if final else kill_before - 1
    record = dict(model=model, mode=mode, kill="after the last save" if final else f"before update {kill_before}")
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        np.savez(folder / "inputs.npz", *args)
        first = invoke(kernel, folder, "stop", steps, -1 if final else kill_before)
        record["stop_exit_code"] = first.returncode
        if first.returncode != KILLED:
            record.update(restart_as_planned=False, result_same=None, passed=False,
                          problem="the first attempt was not killed at the planned point",
                          stderr=first.stderr[-1500:])
            return record
        snapshots = list(folder.glob("pythia-*/store.pickle"))
        assert len(snapshots) == 1, snapshots
        with snapshots[0].open("rb") as handle:
            index, saved, iterator = pickle.load(handle)
            assert not handle.read(1)
        sentinel = object()
        log, = folder.glob("results/*/*.tsv")
        sizes = [int(line.split()[1]) for line in log.read_text().splitlines()]
        record.update(saved_index=index, iterator_exhausted=next(iter(iterator), sentinel) is sentinel,
                      saved_parts=len(saved), final_snapshot_bytes=snapshots[0].stat().st_size,
                      size_log_entries=len(sizes), size_log_last=sizes[-1] if sizes else None,
                      total_bytes_written=sum(sizes))
        second = invoke(kernel, folder, "resume", steps, -1 if final else kill_before)
        if second.returncode != 0:
            record.update(restart_as_planned=False, result_same=None, passed=False,
                          problem="the restart failed", stderr=second.stderr[-1500:])
            return record
        status = json.loads(second.stdout.splitlines()[-1])
        record.update(loaded=status["loaded"], updates_after_restart=status["iterations"],
                      recovered_message="Recovering from snapshot" in second.stderr)
        with np.load(folder / "result.npz") as data:
            assert data.files == [f"arr_{j}" for j in range(len(data.files))]
            actual = [data[k] for k in data.files]
    expected_parts = parts_of(expected)
    record["container_same"] = status["container"] == type(expected).__name__
    record["parts_same_length"] = len(actual) == len(expected_parts)
    record["parts_equal"] = [same_bytes(a, b) for a, b in zip(actual, expected_parts)]
    record["restart_as_planned"] = bool(
        index == saved_at and record["iterator_exhausted"] == final
        and record["size_log_entries"] == saved_at + 1
        and record["size_log_last"] == record["final_snapshot_bytes"] and record["loaded"] == [saved_at]
        and record["updates_after_restart"] == list(range(saved_at + 1, steps)) and record["recovered_message"])
    if not (record["container_same"] and record["parts_same_length"]):
        # A different container or number of parts: report it; do not index or predict with it.
        record.update(predictions_equal=None, result_same=False, passed=False,
                      difference="the result has a different structure")
        return record
    if predict is False:
        record["predictions_equal"] = None        # not applicable
    else:
        rebuilt = type(expected)(actual) if isinstance(expected, (tuple, list)) else actual[0]
        record["predictions_equal"] = same_bytes(predict(rebuilt), predict(expected))
    record["result_same"] = bool(all(record["parts_equal"]) and record["predictions_equal"] is not False)
    record["passed"] = bool(record["restart_as_planned"] and record["result_same"])
    return record


def verdict(records, planned, expected_differs, key):
    """Problems (a list of messages; empty means everything is as expected).
    key(record) names a case; planned and expected_differs are lists of such names."""
    problems = []
    message = exactly_once([key(r) for r in records], planned, "cases")
    if message:
        problems.append(message)
    invalid = sorted(key(r) for r in records if r.get("restart_as_planned") is not True)
    if invalid:
        problems.append(f"the restart did not run as planned for {invalid}")
    differs = {key(r) for r in records if r.get("restart_as_planned") is True and r["result_same"] is not True}
    wanted = {tuple(e) for e in expected_differs}
    if differs != wanted:
        problems.append(f"a different result for {sorted(differs)}, expected exactly {sorted(wanted)}")
    return problems


def main(out, label, models=",".join(MODELS)):
    sys.path.insert(0, str(LAB))
    import pythia
    from bench import STEPS
    from cases import make_case
    from instrument import generate_instrumented_file_text
    from recovery_worker import load_kernel
    chosen = models.split(",")
    unknown = sorted(set(chosen) - set(MODELS))
    if unknown or not chosen:
        sys.exit(f"unknown programs {unknown}; choose from {list(MODELS)}")
    dataset, seed = EXPECTED["strict_last"]["dataset"], EXPECTED["strict_last"]["seed"]
    results = dict(label=label, pythia=str(Path(pythia.__file__).parent), dataset=dataset, seed=seed,
                   programs=chosen, complete=chosen == list(MODELS), records=[])
    with tempfile.TemporaryDirectory() as generated:
        for model in chosen:
            steps = STEPS[model]
            assert steps == EXPECTED["steps"][model], (model, steps)
            args, xt, _ = make_case(model, dataset, seed, steps)
            expected = load_kernel(LAB / (model + ".py"))(*args)
            for mode in modes_of(model):
                folder = Path(generated) / model
                folder.mkdir(exist_ok=True)
                kernel = folder / (mode + ".py")
                if mode == "ideal":
                    kernel.write_text((LAB / "ideal" / (model + ".py")).read_text())
                else:
                    kernel.write_text(generate_instrumented_file_text(mode, LAB / (model + ".py"), "run"))
                commit, = [n for n in ast.walk(ast.parse(kernel.read_text())) if isinstance(n, ast.Call)
                           and isinstance(n.func, ast.Attribute) and n.func.attr == "commit"]
                record = check(model, mode, kernel, args, xt, steps, expected)
                record["saved_names"] = [ast.unparse(a) for a in commit.args]
                results["records"].append(record)
                print(model, mode, "PASS" if record["passed"] else "FAIL",
                      record.get("parts_equal"), record.get("problem", ""), flush=True)
    passed = sum(r["passed"] for r in results["records"])
    results["summary"] = f"{passed} of {len(results['records'])} program-mode pairs passed"
    print(results["summary"])
    planned = [(m, mode) for m in chosen for mode in modes_of(m)]
    expected = [e for e in EXPECTED["strict_last"]["result_differs"][label] if e[0] in chosen]
    problems = verdict(results["records"], planned, expected, lambda r: (r["model"], r["mode"]))
    results["as_expected"] = not problems
    results["expected_result_differs"] = expected
    Path(out).write_text(json.dumps(results, indent=2) + "\n")
    if problems:
        sys.exit("NOT AS EXPECTED: " + "; ".join(problems))
    print("all outcomes as expected for", label)


if __name__ == "__main__":
    if sys.argv[1] == "--child":
        child(*sys.argv[2:])
    else:
        main(*sys.argv[1:])
