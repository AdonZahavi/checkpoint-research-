"""Random programs for the links of fixes 2 and 3, tested as in sharing.py (stopped once, and stopped twice).

    python random_sharing.py ORIGINAL KIND [--programs N] [--seed S] [--out FILE]

KIND: `lists` (rows of a list are swapped, replaced and written), `dicts` (keys(), values() and items() of a dict),
`steps`, `reversed`, `columns` and `objects` (inputs that are part of a bigger array, or hold Python objects).
Counts the programs that are right with the original after every stop and wrong with the fixes.
"""
import argparse
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import sharing

ARRAYS = {
    "steps": lambda np: (np.arange(24.0)[::3], np.ones(16)[1::2]),
    "reversed": lambda np: (np.arange(8.0)[::-1], np.ones(16)[::-2]),
    "columns": lambda np: (np.arange(24.0).reshape(8, 3)[:, 1], np.asfortranarray(np.ones((8, 2)))[:, 0]),
    "objects": lambda np: (np.arange(8).astype(object), np.ones(8, dtype=object)),
}


def loops(rng, before, start, body, set_again, after, names):
    """`names` are used in one of the two patterns that fixes 2 and 3 repair."""
    def some(lines, low, high):
        return [rng.choice(lines)() for _ in range(rng.randint(low, high))]
    if rng.random() < 0.5:
        code = [*before, "for k in range(2):", *("    " + s for s in start()), "    for i in range(3):  # type: int",
                *("        " + s for s in some(body, 1, 4) + set_again())]
    else:
        branch = some(body, 0, 2) + set_again()
        other = some(body, 1, 3)
        if rng.random() < 0.5:
            branch, other = other, branch
        end = ["    else:", *("        " + s for s in other)] if rng.random() < 0.7 else [
            "        continue", *("    " + s for s in other)]
        code = [*before, *start(), "for i in range(3):  # type: int", *("    " + s for s in some(body, 0, 3)),
                f"    if {rng.choice(('i == 0', 'i == 1', 'i < 2', 'i // 2 * 2 == i'))}:", *("        " + s for s in branch), *end]
    return "\n" + "\n".join("    " + s for s in code + after + [f"return {rng.choice(('t', 't', names))}"]) + "\n"


def lists(rng):
    one = lambda: rng.choice("cdb")
    row = lambda: rng.choice(("rows[0]", "rows[1]", "c", "d", "b", "x"))
    set_again = lambda: rng.choice((["rows[0] = c", "rows[1] = d"], ["rows[0] = d", "rows[1] = c"], [f"b = {row()}"],
                                    [f"b = {row()}", f"rows[0] = {one()}"], ["rows = [c, d]"], [f"c = {row()}", f"d = {row()}"]))
    start = lambda: [f"rows = [{rng.choice('cdx')}, {rng.choice('cdy')}]", f"b = {rng.choice(('c', 'd', 'x', 'rows[0]', 'rows[1]'))}"]
    body = (lambda: f"t = (t * 3 + {row()}[0]) % 1009", lambda: f"t = (t * 3 + {row()}[0]) % 1009", lambda: f"{row()}[0] = i + {rng.randint(3, 9)}",
            lambda: f"rows[{rng.randint(0, 1)}] = {rng.choice('cdbx')}", lambda: f"b = {row()}", lambda: "t = t + i")
    after = [rng.choice((f"{row()}[0] = 77", f"t = t * 3 + {row()}[0]", "t = t + 1")) for _ in range(rng.randint(0, 2))]
    return sharing.L, loops(rng, ["c = [1, 2]", "d = [3, 4]", "t = 0"], start, body, set_again, after, "t + b[0] * 7 + rows[0][0] * 1000")


def dicts(rng):
    view = lambda: rng.choice(("d.keys()", "d.values()", "x.keys()", "x.values()", "d.values()"))
    body = (lambda: "t = (t * 3 + sum_of(b)) % 1009",
            lambda: "t = (t * 3 + sum_of(c)) % 1009", lambda: f"d[{rng.randint(1, 3)}] = i + 5", lambda: f"x[{rng.randint(1, 3)}] = i + 5",
            lambda: f"c = {view()}", lambda: "t = t + i")
    after = [rng.choice(("d[1] = 77", "x[1] = 77", "t = t * 3 + sum_of(b)")) for _ in range(rng.randint(0, 2))]
    text = loops(rng, ["d = {1: 2, 3: 4}", "t = 0"], lambda: [f"b = {view()}", f"c = {view()}"], body, lambda: [f"b = {view()}"], after, "t")
    lines = []
    for line in text.split("\n"):             # sum_of(b) as a loop, which Pythia understands
        if "sum_of(" in line:
            space, name = line[:len(line) - len(line.lstrip())], line[line.index("sum_of(") + 7]
            lines += [f"{space}for v in {name}:", f"{space}    t = (t * 3 + v) % 1009"]
        else:
            lines.append(line)
    return DICTS, "\n".join(lines)


def arrays(rng):
    part = lambda n: rng.choice((n, n, n + "[:]", n + "[1:]", n + "[:3]", n + "[1:4]"))
    source = rng.choice("xy")
    body = (lambda: f"t = (t * 3 + {rng.choice(('b', 'b', 'c', source))}[{rng.randint(0, 1)}]) % 1009",
            lambda: f"{source}[{rng.randint(0, 2)}] = i + {rng.randint(3, 9)}", lambda: f"{source}[{rng.randint(0, 2)}] = i + 2",
            lambda: f"c = {part(rng.choice('xy'))}", lambda: "t = t + i")
    after = [f"{source}[{n}] = {rng.randint(5, 9)}" for n in range(rng.randint(0, 3))] + ["t = t * 3 + b[0]"] * rng.randint(0, 1)
    text = loops(rng, ["t = 0.0"], lambda: [f"b = {part(source)}", f"c = {part('x')}"], body,
                 lambda: [f"b = {part(source)}"], after, "t + b[0]")
    if rng.random() < 0.7:      # every update writes the input first, so the original does not need its old content
        lines = text.split("\n")
        at = next(n for n, line in enumerate(lines) if "# type: int" in line) + 1
        space = " " * (len(lines[at]) - len(lines[at].lstrip()))
        lines[at:at] = [f"{space}{source}[{n}] = i + {rng.randint(3, 9)}" for n in range(5)] + [f"{space}t = (t * 3 + b[0]) % 1009"]
        text = "\n".join(lines)
    return sharing.A, text


DICTS = "x: dict[int, int], y: list[int]", "int"


def worker(root, kind, seed, count):
    rng, old = random.Random(seed), sharing.inputs

    def inputs(types):
        if kind in ARRAYS:
            import numpy as np
            return ARRAYS[kind](np)
        return ({1: 5, 3: 6}, [1, 2]) if kind == "dicts" else old(types)

    sharing.inputs = inputs
    sharing.PROGRAMS = {}
    while len(sharing.PROGRAMS) < count:
        program = (lists if kind == "lists" else dicts if kind == "dicts" else arrays)(rng)
        try:
            space = {}
            exec(sharing.text(*program), space)
            space["run"](*inputs(program[0]))
        except Exception:
            continue
        sharing.PROGRAMS[str(len(sharing.PROGRAMS))] = program
    sharing.worker(root)


def main():
    if sys.argv[1] == "--worker":
        return worker(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("original", type=Path)
    parser.add_argument("kind", choices=("lists", "dicts", *ARRAYS))
    parser.add_argument("--programs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--show", type=int, default=0, help="print this many of the programs that became wrong")
    parser.add_argument("--fixed", type=Path, default=Path(__file__).resolve().parents[1] / "pythia-fixed")
    parser.add_argument("--out", type=Path)
    options = parser.parse_args()
    roots = {"original": options.original.resolve(), "fixed": options.fixed.resolve()}
    running = {version: subprocess.Popen(
        [sys.executable, "-W", "ignore", __file__, "--worker", str(roots[copy]), options.kind, str(options.seed), str(options.programs)],
        env=os.environ | {"PYTHIA_FIXES": fixes, "PYTHONHASHSEED": "0"}, stdout=subprocess.PIPE, text=True)
        for version, (copy, fixes) in sharing.VERSIONS.items()}
    reports = {version: json.loads(process.communicate()[0]) for version, process in running.items()}
    first = reports["original"]
    accepted = [n for n in first if "refused" not in first[n]]
    bad = lambda r: bool("refused" in r or r["wrong"] or r["wrong after two stops"] or not r["whole"])
    right = [n for n in accepted if not bad(first[n])]
    summary = {"kind": options.kind, "seed": options.seed, "accepted": len(accepted), "right with the original": len(right)}
    for version in list(reports)[1:]:
        now = reports[version]
        broken = [n for n in right if bad(now[n])]
        summary[version] = {"add a variable": sum(now[n].get("code") != first[n]["code"] for n in right), "became wrong": broken,
                            "became right": sum(bad(first[n]) and not bad(now[n]) for n in accepted)}
        for n in broken[:options.show]:
            print(version, n, now[n], file=sys.stderr)
    print(json.dumps(summary))
    if options.out:
        options.out.write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
