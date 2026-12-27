"""Measure what checkpointing costs: time and extra memory per update, for the original Pythia and Pythia 1.5.

    python cost_test.py PYTHIA_FOLDER [--also NAME=FOLDER ...] [--loops 1,3] [--scale 20] [--out FILE]

PYTHIA_FOLDER is an unchanged copy of the original (revision 7105170). `--also` adds other versions
of Pythia 1.5 (their `pythia-1.5` folders). All of them run the 16 rebuilt loops, which are the
scikit-learn programs that the original accepts too. For every loop and version:
- time per update: what one call of `commit` takes (choosing, copying and writing). Median over the
  updates of a run, then the median of the runs. The versions take turns;
- time at the start: what the run-time part does before the first update;
- extra memory: the largest amount of new memory while `commit` runs, measured in a separate run.
Files are written to memory (/dev/shm), so the speed of a disk plays no part.
`--scale` multiplies the number of rows of the inputs that `cases.blobs` makes.
"""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
import tracemalloc
import warnings

HERE = Path(__file__).resolve().parent
RUNS = 7
SCALED = (3, 4, 7, 14)          # loops whose input comes from `blobs` and that stay fast with more rows


def one_run(number, mode, pythia15, scale, action, generated):
    """Run one loop in this process. Returns the numbers for one version."""
    warnings.simplefilter("ignore")
    sys.path[:0] = [str(HERE), str(HERE.parent / "outside-loops")]
    import adapters
    import cases
    import rebuilt_test
    sys.path.insert(0, pythia15)
    if action == "write":                     # the checkpointing versions of all loops, once per version
        rebuilt_test.generate(generated)
        return None
    memory, folder = action == "memory", Path.cwd()
    tempfile.tempdir = os.environ["PYTHIA_CHECKPOINTS"] = str(folder)
    if scale > 1:
        blobs = cases.blobs
        cases.blobs = lambda seed, samples=400, *others, **more: blobs(seed, samples * scale, *others, **more)
    original = mode in ("selective", "locals", "strict")
    persist = rebuilt_test.original_persist() if original else __import__("pythia15.persist").persist
    seconds, sizes, extra, start = [], [], [], [0]
    commit, begin, enter = persist.Loader.commit, persist.Loader.__init__, persist.Loader.__enter__

    def measured_commit(loader, *values):
        if memory:
            before = tracemalloc.get_traced_memory()[0]
            tracemalloc.reset_peak()
        clock = time.perf_counter()
        commit(loader, *values)
        seconds.append(time.perf_counter() - clock)
        if memory:
            extra.append(tracemalloc.get_traced_memory()[1] - before)
        sizes.append(getattr(loader, "last_size", 0) or loader.filename.stat().st_size)

    def timed(function):
        def run(*arguments, **more):
            before, clock = start[0], time.perf_counter()
            result = function(*arguments, **more)
            start[0] = before + time.perf_counter() - clock      # one of these may call another
            return result
        return run

    persist.Loader.commit = measured_commit
    persist.Loader.__init__, persist.Loader.__enter__ = timed(begin), timed(enter)
    if not original:
        persist.call = timed(persist.call)
    module = rebuilt_test.load(generated / f"{number}-{mode}.py")
    adapters.install(number, cases.CASES[number][1], getattr(module, adapters.REBUILT[number][1]))
    if memory:
        tracemalloc.start()
    clock = time.perf_counter()
    cases.CASES[number][4](11, False)
    total = time.perf_counter() - clock
    return {"updates": len(sizes), "seconds": statistics.median(seconds), "start": start[0], "total": total,
            "bytes": statistics.median(sizes), "extra": statistics.median(extra) if extra else None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pythia", type=lambda p: str(Path(p).resolve()))
    parser.add_argument("--also", action="append", default=[])
    parser.add_argument("--loops")
    parser.add_argument("--scale", type=int, default=1)
    parser.add_argument("--one", nargs=5)
    parser.add_argument("--out", type=lambda p: Path(p).resolve())
    options = parser.parse_args()
    if options.one:
        number, mode, folder, action, generated = options.one
        print(json.dumps(one_run(int(number), mode, folder, options.scale, action, Path(generated))), file=sys.__stdout__)
        return
    now = str(HERE.parent / "pythia-1.5")
    versions = {"original": ("selective", now), "locals": ("locals", now),
                "strict": ("strict", now), "inputs": ("inputs", now), "pythia 1.5": ("pythia 1.5", now),
                **{name: ("pythia 1.5", str(Path(folder).resolve()))
                   for name, folder in (text.split("=") for text in options.also)}}
    environment = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", ORIGINAL_PYTHIA=options.pythia)
    loops = [int(n) for n in options.loops.split(",")] if options.loops else SCALED if options.scale > 1 else range(1, 17)
    texts = tempfile.TemporaryDirectory(dir="/dev/shm")
    records = []

    def run(name, number, action):
        mode, folder = versions[name]
        generated = Path(texts.name) / name.replace(" ", "-")
        generated.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir="/dev/shm") as place:
            done = subprocess.run([sys.executable, __file__, options.pythia, "--scale", str(options.scale), "--one",
                                   str(number), mode, folder, action, str(generated)],
                                  cwd=place, env=environment, capture_output=True, text=True)
        if done.returncode:
            sys.exit(f"{number} {name}: {done.stderr[-1500:]}")
        return json.loads(done.stdout.splitlines()[-1])

    for name in versions:
        run(name, 0, "write")
    for number in loops:
        found = {name: [] for name in versions}
        for turn in range(RUNS + 1):
            for name in versions:
                found[name].append(run(name, number, "time" if turn < RUNS else "memory"))
        for name, runs in found.items():
            *timed, last = runs
            record = {"loop": number, "version": name, "scale": options.scale, "updates": last["updates"],
                      "milliseconds_per_update": round(1000 * statistics.median(r["seconds"] for r in timed), 3),
                      "milliseconds_at_start": round(1000 * statistics.median(r["start"] for r in timed), 3),
                      "bytes_per_update": round(last["bytes"]), "extra_memory": round(last["extra"])}
            records.append(record)
            print(*record.values(), sep="\t", flush=True)
    if options.out:
        options.out.write_text(json.dumps(records, indent=1) + "\n")


if __name__ == "__main__":
    main()
