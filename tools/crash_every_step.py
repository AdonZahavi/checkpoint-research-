"""Interrupt the run before each of the 127 updates in turn (one case: 2048 rows, seed 11),
resume in a fresh process, and require the exact tree. For every mode, both tree versions."""
import json, sys, tempfile
from pathlib import Path
import bench

steps = 127
for model in sys.argv[1:] or ("tree", "tree_routed"):
    paths, _ = bench.generate(model)
    with tempfile.TemporaryDirectory() as temp:
        records = bench.recovery(model, paths, steps, Path(temp), datasets=("2048",), seeds=(11,),
                                 schedules=tuple((stop,) for stop in range(steps)))
    by_mode = {}
    for r in records:
        by_mode[r["mode"]] = by_mode.get(r["mode"], 0) + 1
    print(model, "every-step recovery passed:", by_mode, flush=True)
    bench.write_json(bench.OUT / (model + "-every-step.json"),
                     dict(model=model, dataset="2048", seed=11, passed=by_mode, records=records))
