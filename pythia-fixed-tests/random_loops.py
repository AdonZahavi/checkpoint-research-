"""Look for wrong restarts in random programs, with the original Pythia and the fixed copy.

    python random_loops.py PYTHIA_FOLDER [--programs 1000] [--seed 1] [--skip 0] [--fixes 1,2,3]

Every program has one marked loop with random assignments, branches, `break`, `continue` and inner loops.
In half of the programs it is inside an ordinary loop. Variables are numbers, or lists that can be
shared and changed in place. The program is stopped after every update of the marked loop, restarted, and
compared with the run that was never stopped. A stop is an exception that skips the clean-up, not a
killed process. Prints one JSON line.
"""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import random
import re
import shutil
import sys
import tempfile
import types

NUMBERS, LISTS = "abcd", "pq"


def condition(rng):
    return f"rest({rng.choice(NUMBERS)} + i, {rng.randint(2, 4)}) == 0"


def block(rng, depth, loop):
    """Random statements. `loop`: they are directly in the marked loop, where break and continue may stand."""
    lines = []
    for _ in range(rng.randint(1, 3)):
        kind, x, y, z = rng.random(), rng.choice(NUMBERS), rng.choice(NUMBERS), rng.choice(NUMBERS)
        p, q = rng.choice(LISTS), rng.choice(LISTS)
        if kind < 0.35:
            lines.append(f"{x} = rest({y} * 3 + {z} + i, 1009)")
        elif kind < 0.45:
            lines.append(f"{x} = i * 7")
        elif kind < 0.52:
            lines.append(f"{p}[0] = {x}")
        elif kind < 0.57:
            lines.append(f"{x} = {p}[0]")
        elif kind < 0.61:
            lines.append(f"{p} = {q}")
        elif kind < 0.65:
            lines.append(f"{p} = [{x}]")
        elif kind < 0.85 and depth < 2:
            lines += [f"if {condition(rng)}:"] + ["    " + s for s in block(rng, depth + 1, loop)]
            if rng.random() < 0.6:
                lines += ["else:"] + ["    " + s for s in block(rng, depth + 1, loop)]
        elif kind < 0.9 and depth < 2:
            lines += ["for j in range(2):"] + ["    " + s for s in block(rng, depth + 1, False)]
        elif kind < 0.95 and loop and depth:
            lines.append("break")
            break
        elif loop and depth:
            lines.append("continue")
            break
        else:
            lines.append(f"{x} = {y}")
    return lines


def program(rng):
    before = ["a = 1", "b = 2", "c = 3", "d = 4", "p = [5]", "q = [6]"]
    loop = [f"for i in range({rng.randint(1, 5)}):  # type: int"] + ["    " + s for s in block(rng, 0, True)]
    if rng.random() < 0.5:
        around = [f"{rng.choice(NUMBERS)} = {rng.choice((1, 2, 'a', 'b'))}" for _ in range(rng.randint(0, 2))]
        after = [f"{rng.choice(NUMBERS)} = {rng.choice(NUMBERS)} + 1" for _ in range(rng.randint(0, 2))]
        loop = ["for r in range(2):"] + ["    " + s for s in around + loop + after]
    used = rng.sample(NUMBERS, rng.randint(1, 3))
    last = [f"{rng.choice(LISTS)}[0] = 77"] if rng.random() < 0.3 else []
    result = " + ".join(f"{x} * {5000 ** n}" for n, x in enumerate(used))
    if rng.random() < 0.5:
        result += f" + {rng.choice(LISTS)}[0] * {5000 ** 4}"
    body = before + loop + last + [f"return {result}"]
    return ("def rest(x: int, n: int) -> int:\n    return x % n\n\n\ndef run() -> int:\n    \"\"\"Random.\"\"\"\n"
            + "\n".join("    " + s for s in body) + "\n")


class Stop(BaseException):
    pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pythia", type=lambda p: str(Path(p).resolve()))
    parser.add_argument("--programs", type=int, default=1000)
    parser.add_argument("--skip", type=int, default=0, help="do not test the first programs of this seed")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--fixes", default="1,2,3")
    parser.add_argument("--same-address", action="store_true", help="leave memory addresses out of the restart key")
    parser.add_argument("--out", type=lambda p: str(Path(p).resolve()), help="one record for every program")
    parser.add_argument("--dict", action="store_true", help="the marked loop goes over a dict, whose iterator cannot tell what is left")
    parser.add_argument("--show", action="store_true", help="print the programs with a wrong restart")
    options = parser.parse_args()
    os.environ["PYTHIA_FIXES"] = options.fixes
    sys.path.insert(0, options.pythia)
    sys.modules["checkpoint.homegrown_snapshot"] = types.SimpleNamespace(make_snapshotter=lambda step: None)
    import checkpoint
    checkpoint.homegrown_snapshot = sys.modules["checkpoint.homegrown_snapshot"]
    from checkpoint import persist
    from pythia.analysis import analyze_and_transform
    os.chdir(options.pythia)                  # Pythia looks for its type notes here
    commit, state = persist.Loader.commit, {"calls": 0, "stop": 0, "bytes": 0}
    write, records = persist.atomic_write_file, []

    def written(path, data):
        state["bytes"] += len(data)
        write(path, data)

    persist.atomic_write_file = written

    def counted(loader, *values):
        commit(loader, *values)
        state["calls"] += 1
        if state["calls"] == state["stop"]:
            raise Stop

    persist.Loader.commit = counted
    if options.same_address:
        # The key that recognises a restart contains the printed iterator of the outer loop, with its
        # memory address. So a later round continues from its checkpoint only if the address is the same
        # by chance, and otherwise starts again. Here it always continues.
        compute_hash = persist.compute_hash
        persist.compute_hash = lambda file, env: compute_hash(file, re.sub(r" at 0x[0-9a-f]+", "", repr(env)))
    persist.os.fsync = lambda file: None      # nothing here survives a power cut, and need not
    rng = random.Random(options.seed)
    count = dict(programs=0, refused=0, stops=0, wrong=0, errors=0, programs_with_wrong=0)
    with tempfile.TemporaryDirectory(dir="/dev/shm") as root:
        os.chdir(root)
        for n in range(options.programs):
            text = program(rng)
            if n < options.skip:
                continue
            path = Path(root) / "k" / "program.py"
            path.parent.mkdir(exist_ok=True)
            path.write_text(text)
            plain = {}
            exec(text, plain)
            expected = plain["run"]()
            os.chdir(options.pythia)
            try:
                code = analyze_and_transform(path, "run", simplify=False)
            except Exception as error:
                count["refused"] += 1
                count.setdefault("reasons", {}).setdefault(f"{type(error).__name__}: {error}"[:70], 0)
                count["reasons"][f"{type(error).__name__}: {error}"[:70]] += 1
                continue
            finally:
                os.chdir(root)
            if options.dict:
                code = re.sub(r"iterate\((range\(\d\))\)", r"iterate(dict.fromkeys(\1))", code)
                assert "iterate(dict" in code
            path.write_text(code)
            count["programs"] += 1
            wrong = 0

            def run(folder, stop=0):
                tempfile.tempdir = folder
                state.update(calls=0, stop=stop, bytes=0)
                space = {"__file__": str(path)}
                with contextlib.redirect_stderr(io.StringIO()):
                    exec(compile(code, str(path), "exec"), space)
                    return space["run"]()

            def attempt(folder):
                try:
                    return run(folder) == expected
                except Exception:
                    count["errors"] += 1
                    return False

            folder = tempfile.mkdtemp(dir=root)
            wrong += not attempt(folder)
            calls, size = state["calls"], state["bytes"]
            wrong_stops = []
            for k in range(1, calls + 1):
                folder = tempfile.mkdtemp(dir=root)
                try:
                    run(folder, k)
                except Stop:
                    pass
                except Exception:
                    continue                  # it already failed without a stop
                count["stops"] += 1
                good = attempt(folder)
                wrong += not good
                count["wrong"] += not good
                if not good:
                    wrong_stops.append(k)
                shutil.rmtree(folder)
            if wrong and options.show:
                print(f"program {n}, {wrong} wrong of {calls} stops\n{text}\n{code}", file=sys.stderr)
            count["programs_with_wrong"] += bool(wrong)
            [saved] = re.findall(r"transaction\.commit\((.*?)\)\n", code, re.DOTALL)
            records.append({"seed": options.seed, "program": n, "names": sorted(set(re.findall(r"\b[a-dijpqr]\b", saved))),
                            "bytes": size, "stops": calls, "wrong": wrong,
                            "wrong after stop": wrong_stops})
        os.chdir("/")
    if options.out:
        Path(options.out).write_text("[\n" + ",\n".join(map(json.dumps, records)) + "\n]\n")
    print(json.dumps(count))


if __name__ == "__main__":
    main()
