"""Repeat the recorded calls with checkpoints, crash them, and compare with the original function.

    python replay.py CALLS_FOLDER --part functions|methods-a|methods-b --out FILE [--only TEXT]

For every loop, up to `TRY` recorded calls are run, and the two with the most saves are crashed: a
process is killed (SIGKILL) right after the first, the middle and the last save. A new process
makes the same call again. It must continue from the save. Then the returned value, all arguments and NumPy's
global random generator must be equal to those of the original function, byte for byte. A call that
ends in an exception must end in the same one. Set PYTHIA15 to test another copy of Pythia 1.5, and VERSION to
test "strict" (with ORIGINAL_PYTHIA) or "inputs" instead of "static".
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib
import json
import os
from pathlib import Path
import pickle
import resource
import random
import signal
import sys
import tempfile
import types
import warnings

import numpy as np

HERE = Path(__file__).resolve().parent
VERSION = os.environ.get("VERSION", "static")
sys.path[:0] = [str(HERE), str(HERE.parent / "outside-loops"), os.environ.get("PYTHIA15", str(HERE.parent / "pythia-1.5"))]
from forks import serve, servers                                           # noqa: E402
from loops import all_loops                                                 # noqa: E402
from record_calls import find                                         # noqa: E402

TRY = 4
SECONDS = 20
SPLIT_SEED = 20270121
# The 16 loops that were used to write Pythia 1.5.
KNOWN = {"_affinity_propagation", "_bistochastic_normalize", "_kmeans_single_elkan", "_kmeans_single_lloyd",
         "_graphical_lasso", "_get_first_singular_vectors_power_method", "_dict_learning", "_ortho_rotation",
         "_ica_par", "_fit_coordinate_descent", "_fit_multiplicative_update", "_parallel_build_estimators",
         "_spatial_median", "_smacof_single", "_gradient_descent", "randomized_range_finder"}


def parts():
    """The loops of each part. Loops in methods are split in two halves at random, before any test."""
    usable = [l for l in all_loops() if l.kind != "while" and not l.generator]
    methods = sorted((l for l in usable if "." in l.function), key=lambda l: l.name)
    random.Random(SPLIT_SEED).shuffle(methods)
    half = len(methods) // 2
    return {"functions": [l for l in usable if "." not in l.function and l.function not in KNOWN],
            "methods-a": methods[:half], "methods-b": methods[half:]}


# ---------------------------------------------------------------- comparing values

def leaves(value, path="", above=()):
    """The value as a list of (place, contents), for anything that can be pickled."""
    if isinstance(value, (type(None), bool, int, float, complex, str, bytes, type, np.generic, np.dtype,
                          types.ModuleType)):
        yield path, f"{type(value).__name__} {value!r}"
    elif isinstance(value, types.BuiltinFunctionType):
        yield path, f"function {value.__module__}.{value.__qualname__}"
    elif id(value) in above:
        yield path, f"back to level {above.index(id(value))}"
    elif isinstance(value, types.FunctionType):
        yield path, f"function {value.__module__}.{value.__qualname__}"
    else:
        above = (*above, id(value))
        yield path, type(value).__name__
        if isinstance(value, np.ndarray) and value.dtype != object:
            yield path, f"{value.dtype} {value.shape} {hashlib.sha256(value.tobytes()).hexdigest()}"
        elif isinstance(value, np.ndarray):
            yield from leaves(value.tolist(), path + ".object", above)
        elif isinstance(value, dict):
            for key, item in value.items():
                yield from leaves(key, path + ".key", above)
                yield from leaves(item, f"{path}[{str(key)[:30]}]", above)
        elif isinstance(value, (set, frozenset)):
            yield path, str(sorted(str(list(leaves(item, "", above))) for item in value))
        elif isinstance(value, (list, tuple)):
            for k, item in enumerate(value):
                yield from leaves(item, f"{path}[{k}]", above)
        else:
            parts = value.__reduce_ex__(4)
            parts = parts if isinstance(parts, str) or len(parts) > 2 else (*parts, None)
            for k, part in enumerate(parts):
                if k == 2:                    # Python creates an empty __dict__ when somebody looks for it
                    state = part if type(part) is tuple else (part,)
                    state = tuple(None if isinstance(p, dict) and not p else p for p in state)
                    part = state if type(part) is tuple else state[0]
                if part is not None and not isinstance(part, (list, tuple, dict)) and k > 2:
                    part = list(part)          # the iterators that give the items of a list or dict
                yield from leaves(part, f"{path}.{k}" if k != 2 else path, above)


def outcome(function, arguments):
    code = function.__code__
    count = code.co_argcount + code.co_kwonlyargcount
    positional = [arguments[n] for n in code.co_varnames[:code.co_argcount]]
    keywords = {n: arguments[n] for n in code.co_varnames[code.co_argcount:count]}
    if code.co_flags & 4:
        positional += arguments[code.co_varnames[count]]
    if code.co_flags & 8:
        keywords |= arguments[code.co_varnames[count + bool(code.co_flags & 4)]]
    try:
        result = function(*positional, **keywords)
    except Exception as error:
        result = ("raises", type(error).__name__, str(error)[:300])
    everything = {"result": result, "arguments": arguments, "random": np.random.get_state()}
    return list(leaves(everything))


# ---------------------------------------------------------------- one run, in its own process

def worker(module, name, line, call, mode, kill, folder):
    warnings.simplefilter("ignore")
    report = {"sizes": [], "resumed": 0}
    function = find(module, name)
    if mode != "original":
        from pythia15 import persist, transform
        choice_file = Path(folder).parent / "choice.pickle"
        choose = transform.choose

        def remembered(*arguments):
            if not choice_file.exists():
                data = pickle.dumps(choose(*arguments))
                temporary = Path(folder) / "choice"
                temporary.write_bytes(data)
                temporary.replace(choice_file)
            return pickle.loads(choice_file.read_bytes())

        transform.choose = remembered
        if VERSION == "strict":               # the run-time code of the original, see pythia15/strict.py
            resource.setrlimit(resource.RLIMIT_DATA, (2 << 30, 2 << 30))      # some loops use all memory otherwise
            from pythia15.strict import original_persist
            persist = original_persist()
            tempfile.tempdir = folder
            os.chdir(folder)
        commit, begin = persist.Loader.commit, persist.Loader.__init__

        def counted(loader, *values):
            commit(loader, *values)
            report["sizes"].append(loader.filename.stat().st_size if VERSION == "strict" else loader.last_size)
            if len(report["sizes"]) == kill:
                os.kill(os.getpid(), signal.SIGKILL)

        def noted(loader, *arguments):
            begin(loader, *arguments)
            report["resumed"] += bool(loader) if VERSION == "strict" else loader.saves

        persist.Loader.commit, persist.Loader.__init__ = counted, noted
        import inspect
        replacement, report["save"] = transform.checkpoint(module, name, line, folder, version=VERSION)
        function = inspect.unwrap(replacement)
    recorded = pickle.loads(Path(call).read_bytes())
    np.random.set_state(recorded["random"])
    report["result"] = outcome(function, recorded["arguments"])
    return report


def serve_calls():
    for loop in all_loops():
        try:
            importlib.import_module(loop.module)
        except ImportError:
            pass
    serve(worker, SECONDS)


def difference(a, b):
    for name, one in (("original", a), ("with checkpoints", b)):
        if ("[result][0]", "str 'raises'") in one:
            return f"{name} raises " + " ".join(x[1][:200] for x in one if x[0] in ("[result][1]", "[result][2]"))
    for x, y in zip(a, b):
        if x != y:
            return f"{x[0]}: {x[1][:80]} / {y[1][:80]}"
    return "" if len(a) == len(b) else "different length"


def test_loop(loop, calls):
    record = {"loop": loop.name, "kind": loop.kind, "recorded_calls": len(calls)}
    if not calls:
        return {**record, "verdict": "no recorded call"}
    first, second = servers(__file__)
    where = loop.module, loop.function, loop.line
    with tempfile.TemporaryDirectory() as root:
        def fresh():
            return tempfile.mkdtemp(dir=root)

        def varies(call, expected):
            """True if scikit-learn itself does not always give this result, for example with threads."""
            runs = [second.run(fresh(), *where, str(call), "original", 0) for _ in range(20)]
            return any(isinstance(r, str) or r["result"] != expected for r in runs)

        ready, skipped = [], Counter()
        for call in calls[:TRY]:
            a, b = (s.run(fresh(), *where, str(call), "original", 0) for s in (first, second))
            if isinstance(a, str) or isinstance(b, str):
                skipped["original: " + (a if isinstance(a, str) else b)[:120]] += 1
            elif a["result"] != b["result"]:
                skipped["original gives different results: " + difference(a["result"], b["result"])[:120]] += 1
            else:
                plain = first.run(fresh(), *where, str(call), "pythia15", 0)
                if isinstance(plain, str):
                    return {**record, "verdict": "slow" if plain.startswith("longer") else "refused", "detail": plain}
                record["save"] = plain["save"]
                stopped = difference(a["result"], plain["result"])
                if stopped.startswith("with checkpoints raises"):
                    return {**record, "verdict": "refused", "detail": stopped, "call": call.name}
                if plain["result"] != a["result"] and varies(call, a["result"]):
                    skipped["original gives different results in some of 20 runs"] += 1
                    continue
                if plain["result"] != a["result"]:
                    return {**record, "verdict": "wrong without a crash",
                            "detail": difference(a["result"], plain["result"]), "call": call.name}
                ready.append((len(plain["sizes"]), call, a["result"], plain["sizes"]))
        record["not_used"] = dict(skipped)
        if not ready:
            return {**record, "verdict": "no repeatable call"}
        ready.sort(key=lambda r: -r[0])
        if ready[0][0] == 0:
            return {**record, "verdict": "loop not reached"}
        record["crashes"] = []
        for saves, call, expected, sizes in [x for x in ready[:2] if x[0]]:
            for kill in sorted({1, (saves + 1) // 2, saves} - {0}):
                folder = fresh()
                crashed = first.run(folder, *where, str(call), "pythia15", kill)
                if crashed != "killed":
                    result = "not killed: " + str(crashed)[:100]
                else:
                    again = second.run(folder, *where, str(call), "pythia15", 0)
                    if isinstance(again, str):
                        result = "stops: " + again
                    elif again["resumed"] == 0:
                        result = "started again from the beginning, " + (
                            difference(expected, again["result"]) or "correct result")
                    elif again["result"] == expected:
                        result = "correct"
                    elif varies(call, expected):
                        result = "original gives different results"
                    else:
                        result = "wrong: " + difference(expected, again["result"])
                record["crashes"].append({"call": call.name, "saves": saves, "after_save": kill, "result": result})
            record.setdefault("bytes", []).append(round(sum(sizes) / len(sizes)) if sizes else 0)
    record["not_used"] |= Counter(c["result"] for c in record["crashes"] if c["result"].startswith("original"))
    record["crashes"] = [c for c in record["crashes"] if not c["result"].startswith("original")]
    if not record["crashes"]:
        return {**record, "verdict": "no repeatable call"}
    bad = [c["result"] for c in record["crashes"] if c["result"] != "correct"]
    record["verdict"] = "correct" if not bad else bad[0].split(":")[0].split(",")[0]
    return record


def main():
    if sys.argv[1:] == ["--server"]:
        return serve_calls()
    parser = argparse.ArgumentParser()
    parser.add_argument("calls", type=Path)
    parser.add_argument("--part", required=True)
    parser.add_argument("--only", default="")
    parser.add_argument("--out", type=Path)
    options = parser.parse_args()
    loops = [l for l in parts()[options.part] if options.only in l.name]
    calls = {}
    for path in sorted(options.calls.glob("*.pickle"), key=lambda p: hashlib.sha256(p.name.encode()).hexdigest()):
        calls.setdefault(path.name.rsplit("-", 2)[0], []).append(path)
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        records = list(pool.map(lambda l: test_loop(l, calls.get(f"{l.module}:{l.function}", [])), loops))
    for r in records:
        if r["verdict"] != "correct":
            bad = next((c["result"] for c in r.get("crashes", []) if c["result"] != "correct"), "")
            print(r["loop"], "|", r["verdict"], "|", r.get("detail") or bad or r.get("not_used") or "")
    print(Counter(r["verdict"] for r in records), sum(len(r.get("crashes", [])) for r in records), "crashes")
    if options.out:
        options.out.write_text(json.dumps(records, indent=1) + "\n")


if __name__ == "__main__":
    main()
