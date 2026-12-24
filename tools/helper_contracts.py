"""Check every `@new` promise on every call of a real training run (the audit's section 2).

A helper marked `@new` tells Pythia that its result is fresh storage. If it really returned a
view of an argument, Pythia's reasoning about which objects can change would be wrong.
boundary_checks.py tests a few sampled calls. Here every @new helper of a model is wrapped and,
on every call made by a full uninterrupted run, we check that
  1. the result shares no memory with any argument (np.shares_memory, also inside lists),
  2. the call left every argument byte-for-byte unchanged, and
  3. the result shares no memory with the previous result of the same helper (a helper that
     hands out one reused buffer would pass 1 and 2).
Also: the whole training run must leave its own input arrays unchanged (the harness passes the
same input arrays to every mode of a trial).
Each model is run on dataset 256 / seed 11 twice: with the inputs as given (row-major) and with
every input array of two or more dimensions converted to column-major order, the layout that
made `als.columns` return a view before the fix.

What this does NOT show: it only sees the calls these runs make, and it compares a result only
with the arguments of that call and with the previous result of the same helper. A helper that is never called
during training is listed under "never_called" (expected: only dqn.q_values, which is used for
predictions and sampled in boundary_checks.py). Other inputs could still break a promise.
The script exits with an error on any problem or on an unexpected never-called helper.

Usage (inside the pinned image): python tools/helper_contracts.py <out.json>"""
import ast
import importlib
import json
import sys
from pathlib import Path

import numpy as np

LAB = Path(__import__("os").environ.get("LAB_DIR", "/repo/model-lab"))  # LAB_DIR: test a changed copy
sys.path.insert(0, str(LAB))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from expected import EXPECTED  # noqa: E402

MODELS = tuple(EXPECTED["programs"])
LAYOUTS = tuple(EXPECTED["helper_contracts"]["layouts"])
NEVER_CALLED_IN_TRAINING = set(EXPECTED["helper_contracts"]["never_called"])


def arrays(value):
    if isinstance(value, np.ndarray):
        yield value
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from arrays(item)


def fingerprint(value):
    return [(a.shape, a.dtype.str, a.tobytes()) for a in arrays(value)]


def new_helpers(module):
    tree = ast.parse(Path(module.__file__).read_text())
    return [f.name for f in tree.body if isinstance(f, ast.FunctionDef)
            and any(isinstance(d, ast.Name) and d.id == "new" for d in f.decorator_list)]


def column_major(value):
    if isinstance(value, np.ndarray) and value.ndim >= 2:
        return np.asfortranarray(value)
    if isinstance(value, tuple):
        return tuple(column_major(v) for v in value)
    return value


def main(out):
    import bench
    from cases import make_case
    report = {}
    for model in MODELS:
        module = importlib.import_module(model)
        names = new_helpers(module)
        for layout in LAYOUTS:
            calls, problems, previous = {n: 0 for n in names}, [], {}
            originals = {n: getattr(module, n) for n in names}

            def wrap(name, function):
                def checked(*args):
                    before = [fingerprint(a) for a in args]
                    result = function(*args)
                    calls[name] += 1
                    # Keeping the previous result alive also stops its memory from being reused.
                    if any(np.shares_memory(r, old) for r in arrays(result) for old in arrays(previous.get(name))):
                        problems.append(f"{name} result shares memory with its previous result")
                    previous[name] = result
                    for position, (arg, old) in enumerate(zip(args, before)):
                        if fingerprint(arg) != old:
                            problems.append(f"{name} changed argument {position}")
                        for r in arrays(result):
                            if any(np.shares_memory(r, a) for a in arrays(arg)):
                                problems.append(f"{name} result shares memory with argument {position}")
                    return result
                return checked

            for name in names:
                setattr(module, name, wrap(name, originals[name]))
            try:
                args, _, _ = make_case(model, "256", 11, bench.STEPS[model])
                if layout == "column-major":
                    args = column_major(args)
                inputs_before = [fingerprint(a) for a in args]
                module.run(*args)
                for position, (arg, old) in enumerate(zip(args, inputs_before)):
                    if fingerprint(arg) != old:
                        problems.append(f"run changed its input {position}")
            finally:
                for name in names:
                    setattr(module, name, originals[name])
            report[f"{model} {layout}"] = dict(calls=calls, problems=sorted(set(problems)))
            print(model, layout, "calls", sum(calls.values()), "problems", sorted(set(problems)) or "none",
                  flush=True)
    bad = [k for k, v in report.items() if v["problems"]]
    helpers = {f"{k.split()[0]}.{n}" for k, v in report.items() for n in v["calls"]}
    called = {f"{k.split()[0]}.{n}" for k, v in report.items() for n, c in v["calls"].items() if c}
    total_calls = sum(c for v in report.values() for c in v["calls"].values())
    never = sorted(helpers - called)
    summary = (f"no argument changed and no result overlapped an argument or the previous result in "
               f"{total_calls:,} observed calls of {len(called)} of {len(helpers)} helpers"
               if not bad else "problems in " + ", ".join(bad))
    report.update(summary=summary, helpers=len(helpers), helpers_called=len(called),
                  never_called=never, observed_calls=total_calls)
    print(summary, "| never called:", never)
    runs = sorted(k for k in report if k not in ("summary", "helpers", "helpers_called", "never_called", "observed_calls"))
    wanted = sorted(f"{m} {layout}" for m in MODELS for layout in LAYOUTS)
    report["as_expected"] = bool(not bad and set(never) == NEVER_CALLED_IN_TRAINING and runs == wanted
                                 and len(helpers) == EXPECTED["helper_contracts"]["helpers"])
    Path(out).write_text(json.dumps(report, indent=2) + "\n")
    if not report["as_expected"]:
        sys.exit(f"NOT AS EXPECTED: problems in {bad}; never called {never}, expected "
                 f"{sorted(NEVER_CALLED_IN_TRAINING)}; {len(runs)} of {len(wanted)} program-layout runs; "
                 f"{len(helpers)} helpers, expected {EXPECTED['helper_contracts']['helpers']}")


if __name__ == "__main__":
    main(*sys.argv[1:])
