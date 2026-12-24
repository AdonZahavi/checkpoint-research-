"""Compare the instrumented files that the pinned and the patched Pythia generate.
Run after tools/selections.py wrote <out>/baseline and <out>/fixed.
Expected (tools/expected_cases.json): both versions generate exactly the listed files, two per
program except for the one example that cannot be analysed, and only the two files listed under
"different_with_patch" differ. Identical generated code means the same saved names and the same
checkpoint bytes; it does not by itself guarantee identical timing.
Writes <out>/comparison.json and exits with an error on anything else.
Usage: python tools/compare_selections.py <out>"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from expected import EXPECTED  # noqa: E402

PLAN = EXPECTED["selections"]
EXPECTED_DIFFERENT = set(PLAN["different_with_patch"])
EXPECTED_FILES = {f"{name}/{mode}.py"
                  for name in list(EXPECTED["programs"]) + ["upstream/" + u for u in PLAN["upstream"]]
                  for mode in ("analyze", "naive") if not (mode == "analyze" and name in PLAN["cannot_analyse"])}
assert len(EXPECTED_FILES) == PLAN["files"]


def main(out):
    base, fixed = Path(out) / "baseline", Path(out) / "fixed"
    a = {p.relative_to(base).as_posix() for p in base.rglob("*.py")}
    b = {p.relative_to(fixed).as_posix() for p in fixed.rglob("*.py")}
    different = sorted(n for n in a & b if (base / n).read_bytes() != (fixed / n).read_bytes())
    report = dict(pairs=len(a & b), identical=len(a & b) - len(different), different=different,
                  only_in_one=sorted(a ^ b))
    report["missing_or_unexpected"] = sorted((a | b) ^ EXPECTED_FILES)
    report["as_expected"] = bool(a == b == EXPECTED_FILES and set(different) == EXPECTED_DIFFERENT)
    (Path(out) / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)
    if not report["as_expected"]:
        sys.exit(f"NOT AS EXPECTED: different {different}, expected {sorted(EXPECTED_DIFFERENT)}; "
                 f"only in one version: {report['only_in_one']}; "
                 f"missing or unexpected files: {report['missing_or_unexpected']}")


if __name__ == "__main__":
    main(*sys.argv[1:])
