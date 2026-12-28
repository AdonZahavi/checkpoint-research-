"""Summarise the result files of the tests, one line per version.

    python summary.py FILE.json [FILE.json ...]

In the files of our older tests the original is called "selective", and "pythia 1.5" or "pythia15" is
static, or the version with the running check if the file name ends in "running". The version
"inputs" is left out.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics
import sys

OUTCOMES = {"correct": "correct", "recovers correctly": "correct",
            "started again": "started again", "did not continue from the save": "started again",
            "starts again from the beginning": "started again", "WRONG": "WRONG", "silently wrong": "WRONG"}


def outcomes(record):
    crashes = record.get("crashes", [])
    if isinstance(crashes, int):                                    # paper_programs.py
        bad = len(record["wrong after save"])
        return ["correct"] * (crashes - bad) + ["WRONG"] * bad
    found = crashes.values() if isinstance(crashes, dict) else [c["outcome"] for c in crashes]
    return [OUTCOMES.get(outcome, "stopped with an error") for outcome in found]


def size(record):
    found = record.get("bytes", record.get("mean bytes", record.get("bytes_per_save")))
    return statistics.mean(found) if isinstance(found, list) and found else found


def refused(record):
    return bool(record.get("error") or record.get("verdict") == "refused"
                or record.get("normal_run", "same") not in ("same", "different"))


def wrong_without_crash(record):
    return (record.get("normal_run") == "different" or record.get("verdict") == "WRONG WITHOUT A CRASH"
            or record.get("same result without a crash") is False or not all(record.get("same_as_scikit_learn", [])))


def cost(records, name_of):
    """For cost_test.py: time and memory divided by those of the original on the same loop."""
    found = {(r["loop"], name_of(r["version"])): r for r in records}
    for version in dict.fromkeys(v for _, v in found):
        line = f"  {version:10}"
        for key, name in (("milliseconds_per_update", "time per save"), ("extra_memory", "extra memory")):
            ratios = [r[key] / found[loop, "original"][key] for (loop, v), r in found.items() if v == version]
            line += f"  {name} {statistics.median(ratios):.1f} times ({min(ratios):.1f} to {max(ratios):.1f})"
        if version != "inputs":
            print(line)


def main():
    for path in map(Path, sys.argv[1:]):
        records = json.loads(path.read_text())
        records = records["records"] if isinstance(records, dict) else records
        own = "running" if path.stem.endswith("running") else "static"
        names = {"selective": "original", "pythia 1.5": own, "pythia15": own, "installed": own + ", unchanged library"}

        def name_of(version):
            return names.get(version, version)

        print(path.name)
        if "milliseconds_per_update" in records[0]:
            cost(records, name_of)
            continue
        versions = defaultdict(list)
        for r in records:
            versions[name_of(r.get("mode") or r["version"])].append(r)

        def key(r):
            return r.get("loop", r.get("case")), r.get("setting")

        def sizes(version, among=versions):
            return {key(r): size(r) for r in among.get(version, []) if size(r) and not refused(r)}

        # Locals can be small because it leaves out what is needed, so only loops that it recovers count.
        # The old code of the version with the running check saves more for Locals than the paper's method
        # does, so for "x-running.json" the numbers of Locals come from "x.json".
        baseline, other = versions, path.with_name(path.name.replace("-running", ""))
        if own == "running" and other.exists():
            records = json.loads(other.read_text())
            baseline = defaultdict(list)
            for r in records["records"] if isinstance(records, dict) else records:
                baseline[r.get("mode") or r["version"]].append(r)
        fair = sizes("locals", baseline)
        for r in baseline.get("locals", []):
            if "WRONG" in outcomes(r):
                fair = {k: v for k, v in fair.items() if k[0] != key(r)[0]}
        fair = {k: v for k, v in fair.items() if k[1] != "full"}
        for version, found in versions.items():
            counts = Counter(outcome for r in found for outcome in outcomes(r))
            if version == "inputs" or not counts and not any(map(refused, found)):
                continue
            line = f"  {version:10} correct {counts['correct']} of {sum(counts.values())}"
            line += "".join(f", {name} {n}" for name, n in counts.items() if name != "correct")
            stopped = sorted({key(r)[0] for r in found if refused(r)}, key=str)
            line += f", refused loops {stopped}" if stopped else ""
            line += ", WRONG WITHOUT A CRASH" if any(map(wrong_without_crash, found)) else ""
            mine, theirs = sizes(version), sizes("original")
            if theirs and version not in ("original", own + ", unchanged library"):
                both = [k for k in mine if k in theirs]
                same = sum(mine[k] == theirs[k] for k in both)
                ratio = statistics.median(mine[k] / theirs[k] for k in both)
                line += f"; size {ratio:.2f} times the original, equal in {same} of {len(both)}"
            elif not theirs and version != "locals" and fair:
                both = [k for k in mine if k in fair]
                line += f"; smaller than Locals in {sum(mine[k] < fair[k] for k in both)} of {len(both)}"
            print(line)


if __name__ == "__main__":
    main()
