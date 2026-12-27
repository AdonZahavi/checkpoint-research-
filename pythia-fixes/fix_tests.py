"""Small test programs for the Pythia problems and for the proposed fixes. Run once with the
pinned Pythia and once with the patched copy first on PYTHONPATH
(tools/in_image.sh ... baseline|fixed ...).

For every program, in Pythia mode and in Locals mode:
  1. Normal run: the instrumented program runs in a fresh process with no interruption and must
     give the result of the original program. (Two programs do not get that far: the
     instrumented code stops with UnboundLocalError.)
  2. Restart tests (tools/strict_last.check), only if the normal run gave the same result: kill
     right after the first save and right after the last save (when the saved iterator is
     already exhausted), restart, and compare with the original program's result.

  exit_value, upstream k_means   a value rebuilt in every update and read only after the loop
  shared_array, shared_list      two names for one object, only one of them rebound in the loop
  branch_write                   a loop body that ends in an if/else
  view_write, view_in_loop       NumPy views: a known limit that no fix here addresses
  rebind_view                    a NumPy view; the patch is WORSE than the pinned Pythia
  param_alias                    a second name for an argument; the patch is WORSE than the pinned Pythia
  param_write                    an argument changed in place: a known limit, not fixed
  unbound_else                   a name saved before it has a value: a bug of the pinned Pythia
  unbound_if                     the same in the other branch; the patch is WORSE than the pinned Pythia
Locals tests: generate the Locals ("naive") version of three small programs, run it
uninterrupted, and compare with the original program.

The script exits with an error unless (a) exactly the planned cases ran, each once, (b) every
restart ran as planned, also where a wrong result is expected, and (c) every outcome is the one
listed for this label under "fix_tests" in tools/expected_cases.json.

Usage: python pythia-fixes/fix_tests.py <out.json> <baseline|fixed>"""
import ast
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TESTS = HERE / "tests"
sys.path.insert(0, "/repo/tools")
sys.path.insert(0, "/repo/model-lab")
from expected import EXPECTED, exactly_once  # noqa: E402

PLAN = EXPECTED["fix_tests"]
FIRST, LAST = PLAN["kills"]


def first_statements(code):
    run = next(n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef) and n.name == "run")
    return [ast.unparse(s).splitlines()[0][:90] for s in run.body[:3]]


def saved_names(code):
    commit, = [n for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Call)
               and isinstance(n.func, ast.Attribute) and n.func.attr == "commit"]
    return [ast.unparse(a) for a in commit.args]


def restart_cases():
    """(name, source file, a function that makes fresh arguments, number of updates)."""
    vector = lambda: [np.array([1.0, 2.0, 3.0]), 4]
    # K-Means: four points with one feature, two clusters, one iteration.
    points = lambda: [np.array([[0.0], [10.0], [2.0], [8.0]]), 2, 1]
    count = lambda: [3]
    array_and_count = lambda: [np.zeros(3), 3]
    cases = [
        ("exit_value", TESTS / "exit_value.py", vector),
        ("upstream k_means", Path("/opt/pythia/experiment/k_means/main.py"), points),
        ("shared_array", TESTS / "shared_array.py", count),
        ("shared_list", TESTS / "shared_list.py", count),
        ("branch_write", TESTS / "branch_write.py", count),
        ("view_write", TESTS / "view_write.py", count),
        ("view_in_loop", TESTS / "view_in_loop.py", count),
        ("rebind_view", TESTS / "rebind_view.py", count),
        ("param_alias", TESTS / "param_alias.py", array_and_count),
        ("param_write", TESTS / "param_write.py", array_and_count),
        ("unbound_else", TESTS / "unbound_else.py", array_and_count),
        ("unbound_if", TESTS / "unbound_if.py", array_and_count),
    ]
    assert [c[0] for c in cases] == list(PLAN["programs"]), "the programs here are not those of expected_cases.json"
    return [(name, source, make, PLAN["programs"][name]) for name, source, make in cases]


def planned_restarts(label):
    """Restart tests are planned where the normal run is expected to give the same result."""
    planned = []
    for name, steps in PLAN["programs"].items():
        for mode in PLAN["modes"]:
            if f"{name}|{mode}" in PLAN["normal_run_not_same"][label]:
                continue
            for kill in ([FIRST, LAST] if steps >= 2 else [LAST]):   # one update: first save = last save
                planned.append((name, mode, kill))
    return planned


def main(out, label):
    import pythia
    from instrument import generate_instrumented_file_text
    from recovery_worker import load_kernel
    from strict_last import check, normal_run, verdict
    report = dict(label=label, pythia=str(Path(pythia.__file__).parent), normal_run=[], restart=[], locals_init=[])
    with tempfile.TemporaryDirectory() as root:
        for name, source, make, steps in restart_cases():
            expected = load_kernel(source)(*make())
            for mode in PLAN["modes"]:
                folder = Path(root) / name.replace(" ", "_") / mode
                folder.mkdir(parents=True)
                kernel = folder / (folder.parent.name + ".py")
                code = generate_instrumented_file_text(mode, source, "run")
                kernel.write_text(code)
                names = saved_names(code)
                plain = dict(model=name, mode=mode, saved_names=names, **normal_run(kernel, make(), steps, expected))
                report["normal_run"].append(plain)
                print("normal run", name, mode, names, plain["result"], flush=True)
                if plain["result"] != "same":
                    continue                # nothing to restart: the program fails without any crash
                for kill_before, point in ((1, FIRST), (None, LAST)):
                    if kill_before is not None and steps < 2:
                        continue
                    record = check(name, mode, kernel, make(), None, steps, expected,
                                   predict=False, kill_before=kill_before)
                    record.update(kill=point, saved_names=names)
                    report["restart"].append(record)
                    print("restart", name, mode, point, names, "PASS" if record["passed"] else "FAIL",
                          record.get("parts_equal"), record.get("problem", ""), flush=True)
        # Where Locals puts its `(None,) * n` line.
        for name in PLAN["locals_init"][label]:
            source = TESTS / (name + ".py")
            args = [np.array([1.0, 2.0, 3.0]), 3]
            expected = load_kernel(source)(*args)
            code = generate_instrumented_file_text("naive", source, "run")
            kernel = Path(root) / name / "naive.py"
            kernel.parent.mkdir()
            kernel.write_text(code)
            record = dict(program=name, first_statements=first_statements(code))
            try:
                actual = load_kernel(kernel)(*args)
                record["result"] = "same" if all(np.array_equal(a, b) for a, b in zip(actual, expected, strict=True)) else "different"
            except Exception as error:
                record["result"] = f"crashed: {type(error).__name__}: {error}"[:200]
            report["locals_init"].append(record)
            print("locals", name, record["result"], record["first_statements"][:2], flush=True)

    problems = []
    every = [(name, mode) for name in PLAN["programs"] for mode in PLAN["modes"]]
    message = exactly_once([(r["model"], r["mode"]) for r in report["normal_run"]], every, "normal runs")
    if message:
        problems.append(message)
    not_same = {f"{r['model']}|{r['mode']}": r["result"] for r in report["normal_run"] if r["result"] != "same"}
    if not_same != PLAN["normal_run_not_same"][label]:
        problems.append(f"normal runs that are not the same: {not_same}, expected {PLAN['normal_run_not_same'][label]}")
    saves_wrong = [(r["model"], r["mode"]) for r in report["normal_run"]
                   if r["result"] == "same" and (r["saves"] != PLAN["programs"][r["model"]] or r["loaded"])]
    if saves_wrong:
        problems.append(f"normal runs without exactly one save per update, or that loaded a snapshot: {saves_wrong}")
    problems += verdict(report["restart"], planned_restarts(label), PLAN["result_differs"][label],
                        lambda r: (r["model"], r["mode"], r["kill"]))
    # "crashed: TypeError: unsupported ..." counts as "crashed: TypeError": the exception type must match.
    locals_seen = {r["program"]: ": ".join(r["result"].split(": ")[:2]) for r in report["locals_init"]}
    if locals_seen != PLAN["locals_init"][label] or len(report["locals_init"]) != len(locals_seen):
        problems.append(f"Locals tests: {locals_seen}, expected {PLAN['locals_init'][label]}")
    report["as_expected"] = not problems
    report["expected_result_differs"] = PLAN["result_differs"][label]
    report["expected_normal_run_not_same"] = PLAN["normal_run_not_same"][label]
    Path(out).write_text(json.dumps(report, indent=2) + "\n")
    if problems:
        sys.exit("NOT AS EXPECTED: " + "; ".join(problems))
    print("all outcomes as expected for", label)


if __name__ == "__main__":
    main(*sys.argv[1:])
