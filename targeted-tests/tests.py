"""Targeted crash tests: early stopping (four ways to end the loop) and NumPy's global random generator.

Each program is run once without interruption, then killed (SIGKILL) right after EVERY save, the
last one included, and restarted. The restart must return exactly the uninterrupted result.

Every attempt runs in its own process, forked from a parent that has only imported libraries. All
memory of an attempt is lost when it is killed; only the snapshot file remains. As a cross-check, the
crashes after the first and after the last save of seed 11 are repeated with tools/strict_last.py,
which starts a new Python for every attempt.

Two separate answers per crash, as in tools/strict_last.py:
  valid        the process was killed after the planned save, the snapshot holds that save, and the
               restart loaded it and continued with the next update;
  result_same  the returned values are byte-for-byte those of the original program.

Usage (in the image):  tests.py <out.json> <baseline|fixed>       run everything with one Pythia
                       tests.py table <folder> <out.md>           write the tables from the two reports
The script fails unless every crash is valid, the original programs behave as described in
conditions(), and the outcomes are exactly those in expected.json."""
import ast
import json
import multiprocessing
import os
import pickle
import signal
import sys
import tempfile
from pathlib import Path

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
import numpy as np  # noqa: E402
import scipy.special  # noqa: E402,F401  (imported before the forks)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
from strict_last import check, same_bytes  # noqa: E402

SEEDS = (11, 29, 47)
MODES = ("analyze", "naive")
EARLY = ("early_stop_check_after", "early_stop_check_in_else", "early_stop_no_else", "early_stop_branches_swapped")
RANDOM = ("random_global", "random_from_step")
MARK = "        # how the loop ends\n"

# Written down before the first run of this script. Versions 1 and 2: the prediction in the answer to the
# proposal. Version 3 and random_global: what the quick check had already shown (quick-check/). Version 4
# and the control: our own prediction. "right": every crash gives the right result.
PREDICTED = {"early_stop_check_after": "right", "early_stop_check_in_else": "wrong",
             "early_stop_no_else": "right", "early_stop_branches_swapped": "right",
             "random_global": "wrong", "random_from_step": "right"}


def case(program, seed):
    rng = np.random.default_rng(seed)
    x, xv = rng.normal(size=(48, 12)), rng.normal(size=(64, 12))
    true = np.where(np.arange(12) < 3, 1.0, 0.0)
    label = lambda m: (rng.random(len(m)) < scipy.special.expit(1.5 * m @ true)).astype(float)
    y, yv = label(x), label(xv)
    if program in EARLY:
        return [x, y, xv, yv, 60, 0.6, 8, 4]          # at most 60 updates, patience 4
    return [x, y, 12, 0.6, 8, seed]


def attempt(kernel, args, folder, kill_after=None):
    """Run `kernel` in a forked process inside `folder`; SIGKILL it when save number kill_after has
    returned. Returns the exit status and, if it finished, what it did."""
    pid = os.fork()
    if pid == 0:
        try:
            os.chdir(folder)
            os.dup2(os.open("stderr.txt", os.O_WRONLY | os.O_CREAT | os.O_TRUNC), 2)
            tempfile.tempdir = str(folder)
            from checkpoint import persist
            from recovery_worker import load_kernel
            run = load_kernel(kernel)
            tree = ast.parse(Path(kernel).read_text(), type_comments=True)
            loop, = [n for n in ast.walk(tree) if isinstance(n, ast.For) and n.type_comment]
            first_line, updates, waits, saves, loads = loop.body[0].lineno, [], [], [0], []

            def trace(frame, event, arg):
                if frame.f_code is run.__code__:
                    if event == "line" and frame.f_lineno == first_line and (
                            not updates or updates[-1] != frame.f_locals["step"]):
                        updates.append(frame.f_locals["step"])
                        waits.append(frame.f_locals.get("wait"))
                    return trace
                if frame.f_code is persist.Loader.move.__code__ and event == "call":
                    loads.append(frame.f_locals["self"].i)
                if frame.f_code is persist.Loader.commit.__code__:
                    if event == "return":
                        saves[0] += 1
                        if saves[0] == kill_after:
                            os.kill(os.getpid(), signal.SIGKILL)
                    return trace
                return None

            sys.settrace(trace)
            result = run(*args)
            sys.settrace(None)
            result = result if isinstance(result, tuple) else (result,)
            Path("done.pickle").write_bytes(pickle.dumps(dict(
                result=[np.asarray(part) for part in result], updates=updates, waits=waits, saves=saves[0], loads=loads)))
            os._exit(0)
        except BaseException as error:
            Path("error.txt").write_text(f"{type(error).__name__}: {error}")
            os._exit(3)
    status = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
    done = folder / "done.pickle"
    return status, pickle.loads(done.read_bytes()) if status == 0 else None


def one_kernel(job):
    """All crashes of one program, mode and seed."""
    program, mode, seed, kernel = job
    args = case(program, seed)
    original = HERE / "programs" / (program + ".py")
    with tempfile.TemporaryDirectory() as root:
        root = Path(root)
        fresh = lambda name: (root / name).mkdir() or root / name
        status, truth = attempt(original, args, fresh("original"))
        assert status == 0, (program, (root / "original/error.txt").read_text())
        same = lambda run: len(run["result"]) == len(truth["result"]) and all(map(same_bytes, run["result"], truth["result"]))
        status, normal = attempt(kernel, args, fresh("normal"))
        record = dict(program=program, mode=mode, seed=seed, updates=len(truth["updates"]), waits=truth["waits"],
                      best_loss=float(truth["result"][1]) if program in EARLY else None,
                      max_updates=args[4] if program in EARLY else args[2],
                      normal_run=dict(exit=status, result_same=status == 0 and same(normal),
                                      same_updates=status == 0 and normal["updates"] == truth["updates"],
                                      saves=normal and normal["saves"]), crashes=[])
        if not record["normal_run"]["result_same"]:
            return record
        for k in range(1, normal["saves"] + 1):
            folder = fresh(f"crash{k}")
            killed, _ = attempt(kernel, args, folder, kill_after=k)
            snapshots = list(folder.glob("pythia-*/store.pickle"))
            index = pickle.loads(snapshots[0].read_bytes())[0] if len(snapshots) == 1 else None
            status, again = attempt(kernel, args, folder)
            crash = dict(after_save=k, killed=killed, snapshot_index=index, restart_exit=status)
            if status == 0:
                ran = again["updates"]
                crash.update(loaded=again["loads"], first_update=ran[0] if ran else None, last_update=ran[-1] if ran else k - 1,
                             result_same=same(again), best_loss=float(again["result"][1]) if program in EARLY else None,
                             stopped_at_same_update=(ran[-1] if ran else k - 1) == truth["updates"][-1])
                crash["valid"] = (killed == -signal.SIGKILL and index == k - 1 and again["loads"] == [k - 1]
                                  and ran == list(range(k, k + len(ran))) and (bool(ran) or k == record["max_updates"]))
            else:
                crash.update(valid=False, error=(folder / "error.txt").read_text())
            record["crashes"].append(crash)
    return record


def cross_check(job):
    """First and last crash of seed 11 again, with a new Python per attempt (tools/strict_last.py)."""
    program, mode, seed, kernel, updates, saves = job
    from recovery_worker import load_kernel
    expected = load_kernel(HERE / "programs" / (program + ".py"))(*case(program, seed))
    out = []
    for k in (1, saves):
        end = k == updates                       # no update left: strict_last's "after the last save"
        r = check(program, mode, kernel, case(program, seed), None, updates, expected, predict=False,
                  kill_before=None if end else k)
        out.append(dict(program=program, mode=mode, after_save=k, killed=r["stop_exit_code"], loaded=r.get("loaded"),
                        updates_after_restart=r.get("updates_after_restart"), result_same=r["result_same"]))
    return out


def generate(job):
    """Write one instrumented program with the Pythia under test; return its saved names."""
    from instrument import generate_instrumented_file_text
    program, mode, kernel = job
    code = generate_instrumented_file_text(mode, HERE / "programs" / (program + ".py"), "run")
    kernel.write_text(code)
    commit, = [n for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Call) and ast.unparse(n.func) == "transaction.commit"]
    return [ast.unparse(a) for a in commit.args]


def conditions(records):
    """What the original programs must do for the test to mean anything."""
    problems = []
    texts = {p: (HERE / "programs" / (p + ".py")).read_text().split('"""', 2)[2] for p in EARLY}
    if len({t.split(MARK)[0] for t in texts.values()}) != 1 or any(t.count(MARK) != 1 for t in texts.values()):
        problems.append("the early-stopping programs differ in more than how the loop ends")
    for seed in SEEDS:
        early = [r for r in records if r["program"] in EARLY and r["seed"] == seed]
        if len({r["updates"] for r in early}) != 1:
            problems.append(f"seed {seed}: the versions stop at different updates without any crash")
        waits = early[0]["waits"]
        if early[0]["updates"] >= early[0]["max_updates"]:
            problems.append(f"seed {seed}: training was not stopped early")
        if not any(a > 0 and b == 0 for a, b in zip(waits, waits[1:])):
            problems.append(f"seed {seed}: `wait` is never reset after a bad update")
    for r in records:
        n, stops = r["normal_run"], r["program"] in EARLY
        if not (n["result_same"] and n["same_updates"] and n["saves"] == r["updates"] - stops):
            problems.append(f"normal run of {r['program']}/{r['mode']}/{r['seed']}: {n}")
        if not all(c["valid"] for c in r["crashes"]) or len(r["crashes"]) != r["updates"] - stops:
            problems.append(f"invalid or missing crash test in {r['program']}/{r['mode']}/{r['seed']}")
    return problems


def main(out, label):
    import pythia
    from checkpoint import persist  # noqa: F401  (imported before the forks)
    import instrument  # noqa: F401
    with tempfile.TemporaryDirectory() as root:
        kernels = {(p, m): Path(root) / f"{p}-{m}" / (p + ".py") for p in EARLY + RANDOM for m in MODES}
        jobs = [(p, m, seed, kernel) for (p, m), kernel in kernels.items() for seed in SEEDS]
        for kernel in kernels.values():
            kernel.parent.mkdir()
        with multiprocessing.get_context("fork").Pool(4) as pool:
            names = pool.map(generate, [(p, m, kernel) for (p, m), kernel in kernels.items()], chunksize=1)
            saved = {f"{p}|{m}": n for (p, m), n in zip(kernels, names)}
            records = pool.map(one_kernel, jobs, chunksize=1)
            again = [c for part in pool.map(cross_check, [j + (r["updates"], r["normal_run"]["saves"])
                     for j, r in zip(jobs, records) if j[2] == SEEDS[0]], chunksize=1) for c in part]
    problems = conditions(records)
    for c in again:
        mine = next(r for r in records if (r["program"], r["mode"], r["seed"]) == (c["program"], c["mode"], SEEDS[0]))["crashes"][c["after_save"] - 1]
        c["agrees"] = (c["killed"] == mine["killed"] and c["loaded"] == mine["loaded"] and c["result_same"] == mine["result_same"]
                       and (c["updates_after_restart"] or [c["after_save"] - 1])[-1] == mine["last_update"])
        if not c["agrees"]:
            problems.append(f"the two kinds of restart disagree: {c}")
    outcome = {}
    for program in EARLY + RANDOM:
        for mode in MODES:
            crashes = [c for r in records if (r["program"], r["mode"]) == (program, mode) for c in r["crashes"]]
            wrong = sum(not c.get("result_same") for c in crashes)
            outcome[f"{program}|{mode}"] = dict(crashes=len(crashes), wrong=wrong,
                                                stopped_elsewhere=sum(not c.get("stopped_at_same_update") for c in crashes))
            print(f"{program:28} {mode:8} wrong {wrong:3} of {len(crashes):3}  saves {saved[program + '|' + mode]}", flush=True)
    expected = json.loads((HERE / "expected.json").read_text())[label]
    counts = {k: [v["wrong"], v["crashes"]] for k, v in outcome.items()}
    seen = {k: "right" if v["wrong"] == 0 else "wrong" for k, v in outcome.items()}
    if counts != expected:
        problems.append(f"[wrong, crashes] {counts}, expected {expected}")
    report = dict(label=label, pythia=str(Path(pythia.__file__).parent), image_id=os.environ.get("IMAGE_ID", ""),
                  source_commit=os.environ.get("SOURCE_COMMIT", ""), saved_names=saved, outcome=outcome, predicted=PREDICTED,
                  prediction_right={p: seen[p + "|analyze"] == PREDICTED[p] for p in PREDICTED} if label == "baseline" else None,
                  problems=problems, cross_check=again, records=records)
    Path(out).write_text(json.dumps(report, indent=1) + "\n")
    print("updates until the stop:", {r["seed"]: r["updates"] for r in records if r["program"] == EARLY[0]}, "| `wait` with seed 11:", records[0]["waits"])
    if problems:
        sys.exit("NOT AS EXPECTED:\n  " + "\n  ".join(problems))
    print("all outcomes as expected for", label)


TITLES = {"early_stop_check_after": "1. Stop check after the `if`/`else`",
          "early_stop_check_in_else": "2. Stop check inside the `else`",
          "early_stop_no_else": "3. No `else`",
          "early_stop_branches_swapped": "4. (extra) Version 2 with its branches in the opposite order",
          "random_global": "Batches from NumPy's global generator",
          "random_from_step": "Control: batches rebuilt from the step number"}


def table(folder, out):
    """The tables of results/TABLES.md, from the two reports only."""
    reports = {w: json.loads((Path(folder) / (w + ".json")).read_text()) for w in ("baseline", "fixed")}
    base = reports["baseline"]
    assert not any(r["problems"] for r in reports.values())
    assert len({(r["source_commit"], r["image_id"]) for r in reports.values()}) == 1
    wrong = lambda w, p, m: "{wrong} of {crashes}".format(**reports[w]["outcome"][f"{p}|{m}"])
    lines = ["# Targeted tests: results", "", "Written by `tests.py table` from `baseline.json` and `fixed.json`. Do not edit by hand.",
             f"Code: commit `{base['source_commit'][:12]}`. Image: `{base['image_id'][:19]}`.", "",
             "Each cell is the number of crashes after which the restart returned a **wrong** result.", ""]
    for title, programs in (("Early stopping", EARLY), ("Random generator", RANDOM)):
        lines += [f"## {title}", "", "| Program | Pythia 7105170 | Locals | Patched Pythia (experimental) | Pythia 7105170 saves |", "|---|---:|---:|---:|---|"]
        for p in programs:
            lines.append(f"| {TITLES[p]} | {wrong('baseline', p, 'analyze')} | {wrong('baseline', p, 'naive')} | {wrong('fixed', p, 'analyze')} | "
                         + ", ".join(f"`{n}`" for n in base["saved_names"][p + "|analyze"]) + " |")
        lines.append("")
    lines += ["## What goes wrong in version 2 (Pythia 7105170)", "",
              "| Seed | Updates without a crash | Saves | Wrong after save | Best validation loss, correct | Returned after those crashes | Updates until the stop after those crashes |", "|---:|---:|---:|---|---:|---|---|"]
    for r in base["records"]:
        if (r["program"], r["mode"]) == ("early_stop_check_in_else", "analyze"):
            bad = [c for c in r["crashes"] if not c["result_same"]]
            lines.append(f"| {r['seed']} | {r['updates']} | {len(r['crashes'])} | {', '.join(str(c['after_save']) for c in bad)} | {r['best_loss']:.4f} | "
                         + ", ".join(f"{c['best_loss']:.4f}" for c in bad) + " | " + ", ".join(str(c["last_update"] + 1) for c in bad) + " |")
    Path(out).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    (table if sys.argv[1] == "table" else main)(*sys.argv[2 if sys.argv[1] == "table" else 1:])
