"""The first quick check of the four proposed models (2026-12-26): 6 updates on made-up data, one crash
after every save. It was run before the tests in tests.py were designed. Usage (in the image): quick_check.py"""
import os, sys, tempfile
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
sys.path[:0] = ["/repo/tools", "/repo/pythia-fixes"]
from instrument import generate_instrumented_file_text
from recovery_worker import load_kernel
from strict_last import check, normal_run
from fix_tests import saved_names
STEPS = 6
def args(name):
    r = np.random.default_rng(3)
    if name in ("boosting", "tsne"):
        n = 400
        x = r.normal(size=(n, 5)); y = x[:, 0] + (x[:, 1] > 0)
        return [x, y, x[:4], y[:4], STEPS, 0.5]
    x = r.normal(size=(200, 1)); xv = r.normal(size=(50, 1))
    # best validation weight is 0.5; training goes on to 1.0, so the best model comes early
    return [x, x[:, 0] * 1.0, xv, xv[:, 0] * 0.5, STEPS, 0.3]
def one(job):
    name, mode, root = job
    source = Path(__file__).resolve().parent / "programs" / (name + ".py")
    try:
        code = generate_instrumented_file_text(mode, source, "run")
    except Exception as e:
        return f"{name:16} {mode:8} NOT ANALYSED {type(e).__name__}: {str(e)[:120]}"
    kernel = root / f"{name}-{mode}" / (name + ".py"); kernel.parent.mkdir(); kernel.write_text(code)
    expected = load_kernel(source)(*args(name))
    plain = normal_run(kernel, args(name), STEPS, expected)
    out, size = [], None
    if plain["result"] == "same":
        for k in list(range(1, STEPS)) + [None]:
            r = check(name, mode, kernel, args(name), None, STEPS, expected, predict=False, kill_before=k)
            size = r.get("final_snapshot_bytes", size)
            out.append("pass" if r["passed"] else "WRONG" if r.get("restart_as_planned") else "INVALID " + str(r.get("problem", r.get("stderr", "")))[:80])
    return f"{name:16} {mode:8} saves {saved_names(code)} | normal run {plain['result']} | crash after save 1..{STEPS}: {out} | {size} bytes"
with tempfile.TemporaryDirectory() as t:
    names = sys.argv[1:] or ["early_stop", "early_stop_else", "global_random", "boosting", "tsne"]
    jobs = [(n, m, Path(t)) for n in names for m in ("analyze", "naive")]
    # The analysis itself is not known to be thread-safe: imports first, then one job per worker.
    with ThreadPoolExecutor(3) as pool:
        for line in pool.map(one, jobs):
            print(line, flush=True)
