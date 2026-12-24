"""What the Pythia on PYTHONPATH saves for every model and for the example programs that ship
with Pythia ("upstream", /opt/pythia/experiment).
Writes <out>/<label>/<program>/{analyze,naive}.py and <out>/<label>.json.
Exits with an error unless the programs are exactly the ones in tools/expected_cases.json and the
only one that cannot be analysed is the one listed there, with the error message listed there.
Usage: python tools/selections.py <out> <label>"""
import ast
import json
import sys
from pathlib import Path

from instrument import generate_instrumented_file_text

sys.path.insert(0, str(Path(__file__).resolve().parent))
from expected import EXPECTED  # noqa: E402

LAB = Path("/repo/model-lab")
MODELS = tuple(EXPECTED["programs"])
UPSTREAM = Path("/opt/pythia/experiment")
# Pythia 7105170 cannot analyse one of its own examples (with or without our patch).
CANNOT_ANALYSE = EXPECTED["selections"]["cannot_analyse"]


def commit_args(code):
    calls = [n for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Attribute) and n.func.attr == "commit"]
    assert len(calls) == 1
    return [a.id for a in calls[0].args]


def main(out, label):
    programs = {m: LAB / (m + ".py") for m in MODELS}
    programs.update({"upstream/" + p.parent.name: p for p in sorted(UPSTREAM.glob("*/main.py"))})
    wanted = list(MODELS) + ["upstream/" + name for name in EXPECTED["selections"]["upstream"]]
    if sorted(programs) != sorted(wanted):
        sys.exit(f"NOT AS EXPECTED: programs found {sorted(programs)}, expected {sorted(wanted)}")
    result, errors = {}, {}
    for name, path in programs.items():
        folder = Path(out) / label / name
        folder.mkdir(parents=True, exist_ok=True)
        entry = {}
        for mode in ("analyze", "naive"):
            try:
                code = generate_instrumented_file_text(mode, path, "run")
            except Exception as error:  # recorded; only KNOWN_ERRORS are accepted below
                entry[mode] = {"error": f"{type(error).__name__}: {error}"[:300]}
                errors[name, mode] = entry[mode]["error"]
                continue
            (folder / (mode + ".py")).write_text(code)
            body = next(n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef) and n.name == "run").body
            entry[mode] = {"saves": commit_args(code), "first_statements": [ast.unparse(s)[:80] for s in body[:3]]}
        result[name] = entry
        print(name, {m: e.get("saves", e.get("error")) for m, e in entry.items()}, flush=True)
    (Path(out) / (label + ".json")).write_text(json.dumps(result, indent=2) + "\n")
    known = {(name, "analyze"): message for name, message in CANNOT_ANALYSE.items()}
    if set(errors) != set(known) or any(not errors[k].startswith(known[k]) for k in known):
        sys.exit(f"NOT AS EXPECTED: errors {errors}, expected exactly {known}")
    print(len(programs), "programs instrumented; the only errors are the known ones")


if __name__ == "__main__":
    main(*sys.argv[1:])
