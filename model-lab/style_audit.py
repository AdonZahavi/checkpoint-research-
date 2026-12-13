"""Run in the pinned offline image with the research tree read-only and /out writable."""
import ast
import contextlib
import hashlib
import itertools
import json
import os
import pickle
import random
import statistics as st
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from instrument import generate_instrumented_file_text
from pythia.ast_transform import transform

from bench import write_json
from cases import make_case
from recovery_worker import load_kernel
from style_variants import LAB, STATE, variants

STEPS = {"gradient": 12, "momentum": 12, "forest": 20, "gmm": 15, "mlp": 35}
OUT = Path("/out")
SEEDS = (11, 29, 47)
SIZES = ("2048", "8192")


def inputs(model, dataset, seed, steps):
    if model in ("gradient", "momentum"):
        rng = np.random.default_rng(seed)
        x = np.column_stack((np.ones(int(dataset)), rng.normal(size=(int(dataset), 8))))
        return x, x @ np.linspace(2, -1.5, 9), steps, 0.15
    return make_case(model, dataset, seed, steps)[0]


def check(actual, ref, packed):
    if packed:
        assert actual.ndim == 1
        np.testing.assert_array_equal(actual, np.concatenate([a.ravel() for a in ref]), strict=True)
    elif isinstance(ref, np.ndarray):
        np.testing.assert_array_equal(actual, ref, strict=True)
    else:
        assert type(actual) is type(ref) and len(actual) == len(ref)
        for a, b in zip(actual, ref):
            np.testing.assert_array_equal(a, b, strict=True)


def instrument(folder, source, manual):
    folder.mkdir()
    origin = folder / "original.py"
    origin.write_text(source)
    loop, = [n for n in ast.walk(ast.parse(source, type_comments=True))
             if isinstance(n, ast.For) and n.type_comment]
    paths = {"original": origin}
    fields, errors = {}, {}
    for mode in ("naive", "manual", "analyze"):
        try:
            code = (transform(origin, {"run": {loop.lineno: set(manual)}}) if mode == "manual" else
                    generate_instrumented_file_text(mode, origin, "run"))
        except (AssertionError, NotImplementedError, KeyError, ValueError) as exc:
            if mode != "analyze":
                raise
            errors[mode] = f"{type(exc).__name__}: {exc}"
            continue
        path = folder / f"{mode}.py"
        path.write_text(code)
        paths[mode] = path
        call, = [n for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Attribute) and n.func.attr == "commit"]
        fields[mode] = [arg.id for arg in call.args]
    identical = ("analyze" in paths and paths["analyze"].read_bytes() == paths["manual"].read_bytes())
    return paths, dict(fields=fields, generation_errors=errors, identical_auto_manual_source=identical,
                       source_sha256=hashlib.sha256(source.encode()).hexdigest())


def timings(model, style, paths, args, reference, seed):
    modes = list(paths)
    runners = {mode: load_kernel(path) for mode, path in paths.items()}
    steps = STEPS[model]
    packed = style == "packed_step"
    for run in runners.values():
        check(run(*args), reference, packed)
    if len(modes) == 4:
        orders = [[modes[(j+i) % 4] for j in (0, 1, 3, 2)] for i in range(4)]
    else:
        orders = list(itertools.permutations(modes))
    random.Random(seed).shuffle(orders)
    records = []
    for repeat, order in enumerate(orders):
        for position, mode in enumerate(order):
            start = time.perf_counter()
            actual = runners[mode](*args)
            seconds = time.perf_counter()-start
            check(actual, reference, packed)
            sizes = []
            if mode != "original":
                log = Path("results") / paths[mode].parent.name / f"{mode}.tsv"
                sizes = [int(line.split()[1]) for line in log.read_text().splitlines()]
                assert len(sizes) == steps
            records.append(dict(seed=seed, repeat=repeat, position=position, mode=mode, seconds=seconds, bytes=sizes))
    return records


def summary(rows):
    groups = {mode: [r for r in rows if r["mode"] == mode] for mode in dict.fromkeys(r["mode"] for r in rows)}
    times = {m: 1000*st.median(r["seconds"] for r in rs) for m, rs in groups.items()}
    sizes = {m: st.mean(st.mean(r["bytes"][1:-2]) for r in rs) for m, rs in groups.items() if m != "original"}
    out = dict(median_ms=times, paper_window_mean_bytes=sizes)
    if "analyze" in groups:
        naive = {(r["seed"],r["repeat"]):r for r in groups["naive"]}
        ratios = [r["seconds"]/naive[r["seed"],r["repeat"]]["seconds"] for r in groups["analyze"]]
        out.update(paired_saving_pct=100*(1-st.median(ratios)), paired_saving_iqr_pct=np.quantile(
            100*(1-np.array(ratios)), [.25,.75]).tolist())
    return out


def restart(paths, args, steps, reference, packed, root):
    attempts = []
    for mode, path in paths.items():
        if mode == "original":
            continue
        for stop in (1, steps//2, steps-1):
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                tmp = Path(tmp)
                data, output = tmp/"args.pkl", tmp/"end.pkl"
                data.write_bytes(pickle.dumps(args))
                cmd = [sys.executable, str(LAB/"style_worker.py"), str(path), str(data), str(output)]
                env = dict(os.environ, TMPDIR=str(tmp), STEP="1")
                fail = subprocess.run(cmd, cwd=tmp, env=env | {"FUEL":str(stop+1)}, capture_output=True, text=True, timeout=90)
                assert fail.returncode == 42 and "Recovering from snapshot" not in fail.stderr, fail.stderr
                interrupted_steps = json.loads(fail.stdout.strip().splitlines()[-1])
                assert interrupted_steps == list(range(stop + 1)), interrupted_steps
                cache, = tmp.glob("pythia-*/store.pickle")
                with cache.open("rb") as f:
                    index, _, _ = pickle.load(f)
                assert index == stop-1
                recover = subprocess.run(cmd, cwd=tmp, env=env | {"FUEL":str(steps+1)}, capture_output=True, text=True, timeout=90)
                assert recover.returncode == 0 and "Recovering from snapshot" in recover.stderr, recover.stderr
                replay = json.loads(recover.stdout.strip().splitlines()[-1])
                assert replay == list(range(stop, steps)), replay
                check(pickle.loads(output.read_bytes()), reference, packed)
                attempts.append(dict(mode=mode, durable_updates=stop, saved_zero_based_index=index,
                                     interrupted_steps=interrupted_steps, resumed_steps=replay))
    return attempts


def paper_controls(root):
    records = []
    for model, args in (("trivial", []), ("k_means", ["1000","5"]), ("k_means", ["3000","5"])):
        source = Path("/opt/pythia/experiment") / model / "main.py"
        folder = root / (model + "".join(args))
        folder.mkdir()
        for mode, published in (("analyze","instrumented.py"), ("naive","naive.py")):
            path = folder / (mode+".py")
            code = generate_instrumented_file_text(mode, source, "run")
            path.write_text(code)
            assert ast.dump(ast.parse(code)) == ast.dump(ast.parse(source.with_name(published).read_text()))
            runs = []
            for _ in range(5):
                subprocess.run([sys.executable, str(path), *args], check=True, capture_output=True, timeout=120)
                log = Path("results")/folder.name/(mode+".tsv")
                runs.append([int(line.split()[1]) for line in log.read_text().splitlines()])
            records.append(dict(model=model,args=args,mode=mode,bytes=runs,mean_bytes=st.mean(st.mean(x[1:-2]) for x in runs)))
    return records


def main():
    report = {"pythia":"7105170f6c35fb14ce2ec9806160c1ecb4b1c102","seeds":SEEDS,"sizes":SIZES,"models":{}}
    with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp), open(os.devnull,"w") as quiet:
        root = Path(tmp)
        for model, steps in STEPS.items():
            entries = {}
            for style, source, manual in variants(model):
                paths, info = instrument(root / f"{model}-{style}", source, manual)
                if style == "named":
                    ref_run = load_kernel(paths["original"])
                info.update(trials={}, summary={})
                for dataset in SIZES:
                    trials = []
                    for seed in SEEDS:
                        args = inputs(model,dataset,seed,steps)
                        reference = ref_run(*args)
                        with contextlib.redirect_stderr(quiet):
                            trials.extend(timings(model,style,paths,args,reference,seed))
                    info["trials"][dataset] = trials
                    info["summary"][dataset] = summary(trials)
                args = inputs(model,SIZES[0],SEEDS[0],steps)
                info["recovery"] = restart(paths,args,steps,ref_run(*args),style=="packed_step",root)
                entries[style] = info
                print(model,style,info["summary"]["8192"],info["generation_errors"],flush=True)
            report["models"][model] = entries
        report["paper_controls"] = paper_controls(root)
        write_json(OUT/"style-audit.json", report)


if __name__ == "__main__":
    main()
    from style_checks import main as verify
    verify()
