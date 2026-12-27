"""Measure every checkpoint size again with the code in this commit and compare it with stored result files.

For every program, dataset size and seed this runs the original program and each instrumented
program (Pythia, Locals, and the hand-packed one where it exists) once, the way
model-lab/bench.py does, reads the size log of that run (one number per save), and compares
the whole list with every stored trial of the same program, size, seed and mode. It also
compares the saved names. Time is not measured here.

The stored file must hold exactly the expected trials (tools/expected_cases.json): for every
size, seed and mode, including the uninstrumented one, repeats 0..n-1 once each (n = 6, or 24
for the programs with a hand-packed mode). The new size lists are written to the report
("new_sizes") so that the comparison can be repeated from the report alone.

Usage (in the image):  verify_bytes.py <report.json> <folder with stored <program>.json> [program ...]
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/repo/model-lab")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402  (Or's harness; its own functions are used unchanged)
from expected import EXPECTED, exactly_once, modes_of  # noqa: E402

# The generated programs go to a scratch folder, not into the report folder.
bench.OUT = Path(tempfile.mkdtemp(prefix="verify-bytes-"))


def measure(model, steps):
    paths, selected = bench.generate(model)
    runners = {mode: bench.load_kernel(path) for mode, path in paths.items()}
    sizes = {}
    for dataset in bench.DATASETS:
        for seed in bench.SEEDS:
            args, _, _ = bench.make_case(model, dataset, seed, steps)
            reference = runners["original"](*args)
            for mode in bench.modes_for(model)[1:]:
                bench.check_state(runners[mode](*args), reference)
                log = Path("results") / model / (mode + ".tsv")
                sizes[dataset, seed, mode] = [int(line.split()[1]) for line in log.read_text().splitlines()]
                assert len(sizes[dataset, seed, mode]) == steps, (model, dataset, seed, mode)
    return selected, sizes


def main():
    report_path, stored_folder, wanted = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
    unknown = sorted(set(wanted) - set(EXPECTED["programs"]))
    if unknown:
        sys.exit(f"unknown programs {unknown}; choose from {EXPECTED['programs']}")
    chosen = [m for m in EXPECTED["programs"] if not wanted or m in wanted]
    assert list(bench.DATASETS) == EXPECTED["datasets"] and list(bench.SEEDS) == EXPECTED["seeds"]
    programs, problems = {}, []
    for model in chosen:
        steps = bench.STEPS[model]
        assert steps == EXPECTED["steps"][model] and bench.modes_for(model)[1:] == tuple(modes_of(model))
        stored = json.loads((stored_folder / (model + ".json")).read_text())
        assert stored["steps"] == steps, (model, stored["steps"], steps)
        selected, sizes = measure(model, steps)
        names_same = {mode: stored["selected"].get(mode) == names for mode, names in selected.items()}
        repeats = EXPECTED["timed_repeats"].get(model, EXPECTED["timed_repeats"]["default"])
        grid = [(d, s, mode, r) for d in bench.DATASETS for s in bench.SEEDS
                for mode in ["original"] + modes_of(model) for r in range(repeats)]
        missing = exactly_once([(t["dataset"], t["seed"], t["mode"], t["repeat"]) for t in stored["trials"]],
                               grid, "stored trials")
        trials = [t for t in stored["trials"] if t["mode"] != "original"]
        different = [dict(dataset=t["dataset"], seed=t["seed"], repeat=t["repeat"], mode=t["mode"])
                     for t in trials if t["bytes"] != sizes.get((t["dataset"], t["seed"], t["mode"]))]
        programs[model] = dict(steps=steps, saved_names=selected, saved_names_same=names_same,
                               runs_measured=len(sizes), stored_trials_compared=len(trials),
                               saves_compared=sum(len(t["bytes"]) for t in trials),
                               stored_trials_different=different, stored_trials_problem=missing,
                               new_sizes={"|".join(map(str, key)): value for key, value in sizes.items()})
        if different or missing or not all(names_same.values()) or set(names_same) != {"analyze", "naive"}:
            problems.append(model)
        print(model, "stored trials", len(trials), "different", len(different),
              "names same", all(names_same.values()), missing or "", flush=True)
    report = dict(stored_folder=str(stored_folder), programs=programs,
                  complete=chosen == EXPECTED["programs"], as_expected=not problems)
    report_path.write_text(json.dumps(report, indent=1) + "\n")
    if problems:
        sys.exit(f"NOT AS EXPECTED: stored sizes, names or trials differ for {problems}")
    print("every stored checkpoint size and saved name was measured again and is identical")


if __name__ == "__main__":
    main()
