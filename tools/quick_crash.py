"""Smoke test: two crash points per mode, before the long runs."""
import tempfile
from pathlib import Path
import bench
for model in ("tree", "tree_routed"):
    paths, _ = bench.generate(model)
    with tempfile.TemporaryDirectory() as temp:
        r = bench.recovery(model, paths, 127, Path(temp), datasets=("2048",), seeds=(11,),
                           schedules=((5,), (40, 90)))
    print(model, "ok", sorted({x["mode"] for x in r}), len(r))
