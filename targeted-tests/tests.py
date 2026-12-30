"""Targeted crash tests: ways to write early stopping, and NumPy's global random generator.

Each program is run once without interruption, then killed (SIGKILL) right after EVERY save, the
last one included, and restarted. The restart must return exactly the uninterrupted result.

Every attempt runs in its own process, forked from a worker that has imported the libraries, made the
inputs and generated the code. An attempt's memory is lost when it is killed; only its files remain
(the snapshot and the logs), in a folder used by that one crash and its restart. As a cross-check, the
crashes listed in fresh_points() are repeated with tools/strict_last.py, which starts a new Python for
every attempt; the restart must run the same updates and return the same bytes as the forked one.

verify() decides from the stored report alone. It fails unless every program, mode, seed and save is
present exactly once; every restart loaded the planned save and then ran every remaining update, up to
an observed stop or the last update; the uninterrupted runs behave as described there; and the saves
with a wrong result, and those with another stopping update, are exactly those in expected.json.

Usage (in the image):
  tests.py <out.json> <baseline|fixed>    run everything with one Pythia
  tests.py table <folder> <out.md>        verify both reports and write the tables
  tests.py tamper <folder>                alter copies of the reports; verify() must reject every one"""
import ast
import copy
import hashlib
import json
import multiprocessing
import os
import pickle
import signal
import sys
import tempfile
from pathlib import Path

# /tmp is a memory disk in the image: the snapshots are written there because forcing them to a real disk
# takes most of the time. A killed process does not lose files that it has written, on either kind of disk.
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", TMPDIR="/tmp")
import numpy as np  # noqa: E402
import scipy.special  # noqa: E402,F401  (imported before the forks)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))

MODES = ("analyze", "naive")
EARLY = ("early_stop_check_after", "early_stop_check_in_else", "early_stop_no_else", "early_stop_branches_swapped")
RANDOM = ("random_global", "random_same_batches", "random_from_step")
EXPLORE = ("early_stop_min_delta",)            # added after a review, with the seed that the review chose
SEEDS = {p: (13,) if p in EXPLORE else (11, 29, 47) for p in EARLY + RANDOM + EXPLORE}
LIMIT = {p: 12 if p in RANDOM else 60 for p in SEEDS}                                    # most updates
PATIENCE = 4
KILLED = -signal.SIGKILL
MARK, END = "        # how the loop ends\n", "    return best, best_loss\n"

# Written down before each program's first run in this script (after the quick check of quick-check/).
# Versions 1 and 2: the prediction in the answer to the proposal. Version 3 and random_global: what the
# quick check had shown. The others: ours. "right": every crash gives the right result.
PREDICTED = {"early_stop_check_after": "right", "early_stop_check_in_else": "wrong",
             "early_stop_no_else": "right", "early_stop_branches_swapped": "right",
             "random_global": "wrong", "random_same_batches": "right", "random_from_step": "right"}


def case(program, seed):
    rng = np.random.default_rng(seed)
    x, xv = rng.normal(size=(48, 12)), rng.normal(size=(64, 12))
    true = np.where(np.arange(12) < 3, 1.0, 0.0)
    label = lambda m: (rng.random(len(m)) < scipy.special.expit(1.5 * m @ true)).astype(float)
    y, yv = label(x), label(xv)
    if program in RANDOM:
        return [x, y, LIMIT[program], 0.6, 8, seed]
    return [x, y, xv, yv, LIMIT[program], 0.6, 8, PATIENCE]


def fresh_points(program, seed, saves):
    """The crashes that are repeated with a new Python per attempt."""
    points = {11: (1, saves), 13: (5, 6)}.get(seed, ())
    if program in RANDOM and seed == 29:
        points = (6,)
    if program == "early_stop_check_in_else" and seed == 47:
        points = (8, 9, 12)                    # the last right restart, then two different wrong stops
    return points


def digest(result):
    """Identifies a result: its container, and every part's type, shape and bytes."""
    parts = result if isinstance(result, tuple) else (result,)
    h = hashlib.sha256(type(result).__name__.encode())
    for part in map(np.asarray, parts):
        h.update(f"|{part.dtype.str}{part.shape}|".encode() + part.tobytes(order="C"))
    return h.hexdigest()[:16]


def attempt(kernel, args, folder, kill_after=None):
    """Run `kernel` in a forked process inside `folder`; SIGKILL it when save number kill_after has
    succeeded. Returns the exit status and, if it finished, what it did."""
    pid = os.fork()
    if pid == 0:
        try:
            os.chdir(folder)
            os.dup2(os.open("stderr.txt", os.O_WRONLY | os.O_CREAT | os.O_TRUNC), 2)
            tempfile.tempdir = str(folder)
            np.random.seed()                   # nothing of the parent's global generator is left
            from checkpoint import persist
            from recovery_worker import load_kernel
            saves, loads, updates, waits, end = [], [], [], [], {}
            real_commit, real_move = persist.Loader.commit, persist.Loader.move

            def commit(self, *values):
                real_commit(self, *values)     # an exception here means there was no save
                saves.append(self.i)
                if len(saves) == kill_after:
                    os.kill(os.getpid(), signal.SIGKILL)

            def move(self):
                loads.append(self.i)
                return real_move(self)

            persist.Loader.commit, persist.Loader.move = commit, move
            run = load_kernel(kernel)
            tree = ast.parse(Path(kernel).read_text(), type_comments=True)
            loop, = [n for n in ast.walk(tree) if isinstance(n, ast.For) and n.type_comment]
            first_line = loop.body[0].lineno

            def trace(frame, event, arg):
                if frame.f_code is not run.__code__:
                    return None
                if event == "line" and frame.f_lineno == first_line and (
                        not updates or updates[-1] != frame.f_locals["step"]):
                    updates.append(frame.f_locals["step"])
                    waits.append(frame.f_locals.get("wait"))
                if event == "return":
                    end["wait"] = frame.f_locals.get("wait")
                return trace

            sys.settrace(trace)
            result = run(*args)
            sys.settrace(None)
            Path("done.pickle").write_bytes(pickle.dumps(dict(result=result, updates=updates, waits=waits + [end["wait"]],
                                                              saves=len(saves), loads=loads)))
            os._exit(0)
        except BaseException as error:
            Path("error.txt").write_text(f"{type(error).__name__}: {error}")
            os._exit(3)
    status = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
    if status != 0:
        return status, None
    done = pickle.loads((folder / "done.pickle").read_bytes())
    done["warned"] = "warning" in (folder / "stderr.txt").read_text().lower()
    return status, done


def one_kernel(job):
    """All crashes of one program, mode and seed. Returns the record, and the results to repeat."""
    program, mode, seed, kernel = job
    args = case(program, seed)
    loss = lambda run: float(run["result"][1]) if program not in RANDOM else None
    with tempfile.TemporaryDirectory() as root:
        root = Path(root)
        fresh = lambda name: (root / name).mkdir() or root / name
        status, truth = attempt(HERE / "programs" / (program + ".py"), args, fresh("original"))
        assert status == 0, (program, (root / "original/error.txt").read_text())
        status, normal = attempt(kernel, args, fresh("normal"))
        assert status == 0, (program, mode, (root / "normal/error.txt").read_text())
        record = dict(program=program, mode=mode, seed=seed, result=digest(truth["result"]), best_loss=loss(truth),
                      updates=truth["updates"], waits=truth["waits"],
                      normal=dict(result=digest(normal["result"]), updates=normal["updates"], waits=normal["waits"],
                                  loads=normal["loads"], saves=normal["saves"]), crashes=[])
        repeat = {}
        for k in range(1, normal["saves"] + 1):
            folder = fresh(f"crash{k}")
            killed, _ = attempt(kernel, args, folder, kill_after=k)
            snapshots = list(folder.glob("pythia-*/store.pickle"))
            index, left = None, None
            if len(snapshots) == 1:
                index, _, iterator = pickle.loads(snapshots[0].read_bytes())
                left = len(list(iterator))
            status, again = attempt(kernel, args, folder)
            crash = dict(after_save=k, killed=killed, saved_index=index, updates_left=left, restart_exit=status)
            if status == 0:
                crash.update(loads=again["loads"], updates=again["updates"], final_wait=again["waits"][-1],
                             warned=again["warned"], result=digest(again["result"]), best_loss=loss(again))
                if k in fresh_points(program, seed, normal["saves"]):
                    repeat[k] = again["result"]
            else:
                crash["error"] = (folder / "error.txt").read_text()
            record["crashes"].append(crash)
    return record, repeat


def cross_check(job):
    """One crash again, with a new Python per attempt. Its result is compared with the forked restart's."""
    from strict_last import check
    program, mode, seed, kernel, k, forked = job
    end = k == LIMIT[program]                  # no update left: strict_last's "after the last save"
    r = check(program, mode, kernel, case(program, seed), None, LIMIT[program], forked, predict=False,
              kill_before=None if end else k)
    return dict(program=program, mode=mode, seed=seed, after_save=k, killed=r["stop_exit_code"], saved_index=r.get("saved_index"),
                exhausted=r.get("iterator_exhausted"), loads=r.get("loaded"), updates=r.get("updates_after_restart"),
                same_result_as_forked=r["result_same"])


def generate(job):
    """Write one instrumented program with the Pythia under test; return its saved names."""
    from instrument import generate_instrumented_file_text
    program, mode, kernel = job
    code = generate_instrumented_file_text(mode, HERE / "programs" / (program + ".py"), "run")
    kernel.write_text(code)
    commit, = [n for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Call) and ast.unparse(n.func) == "transaction.commit"]
    return [ast.unparse(a) for a in commit.args]


def failures(record):
    """From one record: the saves with a wrong result, and those with another stopping update."""
    last = lambda c: c["updates"][-1] if c["updates"] else c["after_save"] - 1
    return dict(wrong=[c["after_save"] for c in record["crashes"] if c.get("result") != record["result"]],
                other_stop=[c["after_save"] for c in record["crashes"] if c.get("updates") is None or last(c) != record["updates"][-1]])


def verify(report):
    """Problems found in a stored report (empty: everything is as described at the top)."""
    problems = []
    say = lambda condition, message: condition or problems.append(message)
    texts = {p: (HERE / "programs" / (p + ".py")).read_text().split('"""', 2)[2] for p in EARLY + EXPLORE}
    say(all(t.count(MARK) == 1 and t.count(END) == 1 for t in texts.values())
        and len({(t.split(MARK)[0], t.split(END)[1]) for t in texts.values()}) == 1,
        "the early-stopping programs differ outside the end of the loop")
    records = {}
    for r in report["records"]:
        records.setdefault((r["program"], r["mode"], r["seed"]), []).append(r)
    planned = {(p, m, s) for p in SEEDS for m in MODES for s in SEEDS[p]}
    if set(records) != planned or any(len(v) != 1 for v in records.values()):
        return problems + ["the programs, modes and seeds are not exactly the planned ones, once each"]
    records = {key: v[0] for key, v in records.items()}
    expected = json.loads((HERE / "expected.json").read_text())[report["label"]]
    points = {}
    for (program, mode, seed), r in records.items():
        name, limit, n = f"{program}/{mode}/{seed}", LIMIT[program], len(r["updates"])
        early = program not in RANDOM
        say(r["updates"] == list(range(n)) and (n < limit if early else n == limit), f"{name}: updates of the original program")
        if early:
            say(len(r["waits"]) == n + 1 and r["waits"][-1] == PATIENCE and max(r["waits"][:-1]) < PATIENCE,
                f"{name}: the original did not stop because `wait` reached the patience")
            say(any(a > 0 and b == 0 for a, b in zip(r["waits"], r["waits"][1:])), f"{name}: `wait` is never reset")
        saves = n - early                      # the update that stops the loop is not saved
        say(r["normal"] == dict(result=r["result"], updates=r["updates"], waits=r["waits"], loads=[], saves=saves),
            f"{name}: the run without a crash differs from the original program")
        say([c["after_save"] for c in r["crashes"]] == list(range(1, saves + 1)), f"{name}: not every save was tested once")
        for c in r["crashes"]:
            k, where = c["after_save"], f"{name} after save {c['after_save']}"
            say(c["killed"] == KILLED and c["saved_index"] == k - 1 and c["updates_left"] == limit - k, f"{where}: the crash")
            if c["restart_exit"] != 0:
                problems.append(f"{where}: the restart failed: {c.get('error')}")
                continue
            ran = c["updates"]
            stopped = early and bool(ran) and c["final_wait"] == PATIENCE
            say(c["loads"] == [k - 1] and ran == list(range(k, k + len(ran))) and (stopped or k + len(ran) == limit),
                f"{where}: the restart did not run every update up to its end")
            say(c["warned"] is False, f"{where}: a warning was printed")
        found = failures(r)
        say(found == expected[f"{program}|{mode}"][str(seed)], f"{name}: {found}, expected {expected[f'{program}|{mode}'][str(seed)]}")
        points.update({(program, mode, seed, k): r["crashes"][k - 1] for k in fresh_points(program, seed, saves) if k <= len(r["crashes"])})
    for seed in SEEDS[EARLY[0]]:
        same = lambda programs, *keys: len({json.dumps([records[p, m, seed][k] for k in keys]) for p in programs for m in MODES}) == 1
        say(same(EARLY, "result", "updates", "waits"), f"seed {seed}: the early-stopping versions differ without a crash")
        say(same(RANDOM[:2], "result"), f"seed {seed}: the matched control does not repeat random_global")
    keys = [(c["program"], c["mode"], c["seed"], c["after_save"]) for c in report["cross_check"]]
    if sorted(keys) != sorted(points):
        return problems + ["the crashes repeated in new processes are not exactly the planned ones"]
    for key, c in zip(keys, report["cross_check"]):
        mine = points[key]
        say(c["killed"] == KILLED and c["saved_index"] == mine["saved_index"] and c["exhausted"] == (mine["updates_left"] == 0)
            and c["loads"] == mine["loads"] and c["updates"] == mine["updates"] and c["same_result_as_forked"] is True,
            f"the restart in a new process differs from the forked one: {c}")
    return problems


def write(report, out):
    """One line per crash, so that the file can be read and compared."""
    line = lambda r: json.dumps({k: v for k, v in r.items() if k != "crashes"})[:-1] + ', "crashes": [\n   ' + ",\n   ".join(map(json.dumps, r["crashes"])) + "]}"
    head = {k: v for k, v in report.items() if k not in ("cross_check", "records")}
    Path(out).write_text("{\n " + ",\n ".join(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in head.items())
                         + ',\n "cross_check": [\n  ' + ",\n  ".join(map(json.dumps, report["cross_check"]))
                         + '],\n "records": [\n  ' + ",\n  ".join(map(line, report["records"])) + "]\n}\n")


def main(out, label):
    import pythia
    import instrument  # noqa: F401  (imported before the forks)
    from checkpoint import persist  # noqa: F401
    with tempfile.TemporaryDirectory() as root:
        kernels = {(p, m): Path(root) / f"{p}-{m}" / (p + ".py") for p in SEEDS for m in MODES}
        for kernel in kernels.values():
            kernel.parent.mkdir()
        jobs = [(p, m, seed, kernel) for (p, m), kernel in kernels.items() for seed in SEEDS[p]]
        with multiprocessing.get_context("fork").Pool(4) as pool:
            names = pool.map(generate, [(p, m, kernel) for (p, m), kernel in kernels.items()], chunksize=1)
            pairs = pool.map(one_kernel, jobs, chunksize=1)
            again = pool.map(cross_check, [job + (k, result) for job, (_, repeat) in zip(jobs, pairs)
                                           for k, result in repeat.items()], chunksize=1)
    report = dict(label=label, pythia=str(Path(pythia.__file__).parent), image_id=os.environ.get("IMAGE_ID", ""),
                  source_commit=os.environ.get("SOURCE_COMMIT", ""), predicted=PREDICTED,
                  saved_names={f"{p}|{m}": n for (p, m), n in zip(kernels, names)}, cross_check=again, records=[r for r, _ in pairs])
    write(report, out)
    for (p, m), n in zip(kernels, names):
        wrong, total = count(report, p, m)
        print(f"{p:28} {m:8} wrong {wrong:3} of {total:3}  saves {n}")
    problems = verify(json.loads(Path(out).read_text()))
    if problems:
        sys.exit("NOT AS EXPECTED:\n  " + "\n  ".join(problems))
    print(f"all outcomes as expected for {label}; {len(again)} crashes repeated in new processes agree")


def count(report, program, mode, what="wrong"):
    mine = [r for r in report["records"] if (r["program"], r["mode"]) == (program, mode)]
    return sum(len(failures(r)[what]) for r in mine), sum(len(r["crashes"]) for r in mine)


TITLES = {"early_stop_check_after": "1. Stop check after the `if`/`else`",
          "early_stop_check_in_else": "2. Stop check inside the `else`",
          "early_stop_no_else": "3. No `else`",
          "early_stop_branches_swapped": "4. (extra) Version 2 with its branches in the opposite order",
          "random_global": "Batches from NumPy's global generator",
          "random_same_batches": "Matched control: the same batches, drawn before the loop",
          "random_from_step": "Restart-safe design: batches rebuilt from the step number",
          "early_stop_min_delta": "Version 2 with a minimum improvement of 0.01 (seed 13)"}


def load(folder):
    reports = {w: json.loads((Path(folder) / (w + ".json")).read_text()) for w in ("baseline", "fixed")}
    assert [r["label"] for r in reports.values()] == list(reports)
    assert len({(r["source_commit"], r["image_id"]) for r in reports.values()}) == 1, "the two reports are from different code"
    return reports


def table(folder, out):
    """The tables of results/TABLES.md, counted from the crash records of the two reports."""
    reports = load(folder)
    base = reports["baseline"]
    for report in reports.values():
        assert not verify(report), verify(report)
    cell = lambda w, p, m: "{} of {}".format(*count(reports[w], p, m))
    names = lambda p: ", ".join(f"`{n}`" for n in base["saved_names"][p + "|analyze"])
    lines = ["# Targeted tests: results", "", "Written by `tests.py table` from `baseline.json` and `fixed.json`. Do not edit by hand.",
             f"Code: commit `{base['source_commit'][:12]}`. Image: `{base['image_id'][:19]}`.", "",
             "Each cell is the number of crashes after which the restart returned a **wrong** result, that is, one",
             "different from the run without a crash. All restarts finished normally and printed no warning.", ""]
    for title, programs in (("Early stopping", EARLY), ("Random generator", RANDOM), ("Exploratory: found by an outside review", EXPLORE)):
        lines += [f"## {title}", "", "| Program | Pythia 7105170 | Locals | Patched Pythia (experimental) | Pythia 7105170 saves |", "|---|---:|---:|---:|---|"]
        lines += [f"| {TITLES[p]} | {cell('baseline', p, 'analyze')} | {cell('baseline', p, 'naive')} | {cell('fixed', p, 'analyze')} | {names(p)} |" for p in programs]
        lines.append("")
    lines += ["## The wrong restarts of early stopping (Pythia 7105170)", "",
              "| Program | Seed | Updates without a crash | Saves | Wrong after save | Stopped at another update | Best validation loss, correct | Returned after those crashes | Updates until the stop after those crashes |",
              "|---|---:|---:|---:|---|---:|---:|---|---|"]
    for r in base["records"]:
        bad = [c for c in r["crashes"] if c["after_save"] in failures(r)["wrong"]]
        if bad and r["program"] not in RANDOM:
            lines.append(f"| {TITLES[r['program']].split(' (seed')[0]} | {r['seed']} | {len(r['updates'])} | {len(r['crashes'])} | {', '.join(str(c['after_save']) for c in bad)} | "
                         f"{len(failures(r)['other_stop'])} | {r['best_loss']:.4f} | "
                         + ", ".join(f"{c['best_loss']:.4f}" for c in bad) + " | " + ", ".join(str(c["updates"][-1] + 1) for c in bad) + " |")
    Path(out).write_text("\n".join(lines) + "\n")


def tamper(folder):
    """verify() must accept the two reports as they are and reject every altered copy."""
    def rec(r, p="random_global", m="analyze", s=29):
        return next(x for x in r["records"] if (x["program"], x["mode"], x["seed"]) == (p, m, s))
    v2 = lambda r: rec(r, "early_stop_check_in_else", "analyze", 11)
    fresh = lambda r: next(c for c in r["cross_check"] if len(c["updates"]) > 2)
    swap = lambda c, i, j: c[i].update(after_save=j + 1) or c[j].update(after_save=i + 1) or c.insert(i, c.pop(j)) or c.insert(j, c.pop(i + 1))
    changes = {
        "a restart that ran only its first update": lambda r: rec(r)["crashes"][0].update(updates=[1]),
        "a restart that skipped the updates in the middle": lambda r: rec(r)["crashes"][0].update(updates=[1, 11]),
        "a restart that skipped its first update": lambda r: rec(r)["crashes"][0]["updates"].pop(0),
        "an early-stopping restart that ended without a stop": lambda r: v2(r)["crashes"][0].update(final_wait=1),
        "a restart that loaded another save": lambda r: v2(r)["crashes"][3].update(loads=[2]),
        "a snapshot with another index": lambda r: v2(r)["crashes"][3].update(saved_index=2),
        "a snapshot with another number of updates left": lambda r: v2(r)["crashes"][3].update(updates_left=3),
        "a first attempt that was not killed": lambda r: v2(r)["crashes"][3].update(killed=0),
        "a restart that failed": lambda r: v2(r)["crashes"][3].update(restart_exit=3),
        "a restart that printed a warning": lambda r: v2(r)["crashes"][3].update(warned=True),
        "a right result turned into a wrong one": lambda r: v2(r)["crashes"][3].update(result="0" * 16),
        "a wrong result turned into a right one": lambda r: rec(r)["crashes"][3].update(result=rec(r)["result"]),
        "a wrong and a right save exchanged": lambda r: swap(rec(r)["crashes"], 10, 11),
        "one crash missing": lambda r: v2(r)["crashes"].pop(),
        "one crash twice, in place of another": lambda r: v2(r)["crashes"].__setitem__(3, copy.deepcopy(v2(r)["crashes"][2])),
        "one program and seed missing": lambda r: r["records"].pop(),
        "one program and seed twice": lambda r: r["records"].append(copy.deepcopy(r["records"][0])),
        "a normal run with another result": lambda r: v2(r)["normal"].update(result="0" * 16),
        "a normal run that stopped earlier": lambda r: v2(r)["normal"]["updates"].pop(),
        "versions that differ without a crash": lambda r: (v2(r).update(result="0" * 16), v2(r)["normal"].update(result="0" * 16)),
        "no repeated crashes": lambda r: r.update(cross_check=[]),
        "one repeated crash missing": lambda r: r["cross_check"].pop(),
        "one repeated crash twice, in place of another": lambda r: r["cross_check"].__setitem__(1, copy.deepcopy(r["cross_check"][0])),
        "a repeated crash with a shortened trace": lambda r: fresh(r).update(updates=fresh(r)["updates"][-1:]),
        "a repeated crash with another result": lambda r: fresh(r).update(same_result_as_forked=False),
        "a repeated crash with another iterator": lambda r: fresh(r).update(exhausted=True)}
    accepted = []
    for which, report in load(folder).items():
        assert not verify(report), verify(report)
        for name, change in changes.items():
            altered = copy.deepcopy(report)
            change(altered)
            assert altered != report, name
            if not verify(altered):
                accepted.append(f"{which}: {name}")
    if accepted:
        sys.exit("ACCEPTED ALTERED REPORTS:\n  " + "\n  ".join(accepted))
    print(f"both reports accepted; {2 * len(changes)} of {2 * len(changes)} altered copies rejected")


if __name__ == "__main__":
    commands = {"table": table, "tamper": tamper}
    commands.get(sys.argv[1], main)(*sys.argv[2 if sys.argv[1] in commands else 1:])
