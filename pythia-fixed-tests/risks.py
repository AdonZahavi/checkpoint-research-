"""Try to make fix 1 cause new problems. Situations that the random programs do not contain.

    python risks.py ORIGINAL

Every program calls the loader the way generated code does. It is killed (SIGKILL) at a chosen moment,
restarted, and compared with a run that was never stopped. Moments: "k" is right after the call of `commit`
of update k, "last, before the save" is just before the call of `commit` of the last update.
Compares the original with fix 1 alone.
"""
import json
import os
from pathlib import Path
import pickle
import signal
import subprocess
import sys
import tempfile
import types

N = 5


class Batches:
    """An iterator that computes large items and cannot tell what is left."""

    def __init__(self, count, fails_at=None):
        self.count, self.fails_at, self.position = count, fails_at, 0

    def __iter__(self):
        return self

    def __next__(self):
        if self.position == self.count:
            raise StopIteration
        if self.position == self.fails_at and not Path("repaired").exists():
            os.kill(os.getpid(), signal.SIGKILL)
        self.position += 1
        return bytes([self.position]) * 100_000


def loop(persist, items, step, state):
    """state = step(state, item) for every item, with one checkpoint for every update."""
    with persist.Loader(Path("program.py").resolve(), {}) as transaction:
        if transaction:
            [state] = transaction.move()
        for item in transaction.iterate(items):
            state = step(state, item)
            transaction.commit(state)
    return state


def sums(persist):
    return loop(persist, range(N), lambda total, i: total + i, 0)


def one_update(persist):
    return loop(persist, range(1), lambda total, i: total + 7, 0)


def no_update(persist):
    return loop(persist, range(0), lambda total, i: total + 7, 0)


def own_generator(persist):
    import numpy as np

    def step(state, i):
        rng, total = state
        return rng, total + rng.random()

    return loop(persist, range(N), step, (np.random.default_rng(0), 0.0))[1]


def global_random(persist):
    import numpy as np
    np.random.seed(0)
    return loop(persist, range(N), lambda total, i: total + np.random.random(), 0.0)


def log_file(persist):
    def step(total, i):
        with open("log.txt", "a") as file:
            print(i, file=file)
        return total + i

    loop(persist, range(N), step, 0)
    return Path("log.txt").read_text().split()


def overwritten_file(persist):
    def step(total, i):
        Path("model.txt").write_text(str(total + i))
        return total + i

    loop(persist, range(N), step, 0)
    return Path("model.txt").read_text()


def growing_list(persist):
    work = [3]
    with persist.Loader(Path("program.py").resolve(), {}) as transaction:
        total = 0
        if transaction:
            [work, total] = transaction.move()
        for item in transaction.iterate(work):
            total += item
            if item:
                work.append(item - 1)
            transaction.commit(work, total)
    return total, work


def data_loader(persist):
    return loop(persist, Batches(N), lambda total, item: total + item[0], 0)


def data_loader_stops(persist):
    return loop(persist, Batches(N, fails_at=3), lambda total, item: total + item[0], 0)


def dictionary(persist):
    return loop(persist, {k: 1 for k in "abcde"}, lambda text, item: text + item, "")


def pairs(persist):
    return loop(persist, zip([1, 2, 3, 4, 5], "abcde"), lambda text, item: text + str(item), "")


PROGRAMS = [sums, one_update, no_update, own_generator, global_random, log_file, overwritten_file, growing_list,
            data_loader, data_loader_stops, dictionary, pairs]


def main(original):
    fixed = Path(__file__).resolve().parent.parent / "pythia-fixed"
    if original == "--worker":
        return worker(*sys.argv[2:])
    for root, fixes in ((original, ""), (str(fixed), "1")):
        done = subprocess.run([sys.executable, __file__, "--worker", root], env=os.environ | {"PYTHIA_FIXES": fixes},
                              capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        print("original" if root == original else "fix 1", *done.stdout.splitlines(), sep="\n  ")


def worker(root):
    sys.path.insert(0, root)
    sys.modules["checkpoint.homegrown_snapshot"] = types.SimpleNamespace(make_snapshotter=lambda step: None)
    import checkpoint
    checkpoint.homegrown_snapshot = sys.modules["checkpoint.homegrown_snapshot"]
    from checkpoint import persist
    commit, write = persist.Loader.commit, persist.atomic_write_file

    def attempt(program, folder, kill=0, before=False):
        """(result, updates, bytes), None if killed, or the name of the error."""
        out = Path(folder, "answer")
        out.unlink(missing_ok=True)
        child = os.fork()
        if not child:
            os.chdir(folder)
            os.dup2(os.open(os.devnull, os.O_WRONLY), 2)
            tempfile.tempdir = folder
            Path("program.py").touch()
            seen = {"updates": 0, "bytes": []}

            def counted(loader, *values):
                seen["updates"] += 1
                if before and seen["updates"] == kill:
                    os.kill(os.getpid(), signal.SIGKILL)
                commit(loader, *values)
                if seen["updates"] == kill:
                    os.kill(os.getpid(), signal.SIGKILL)

            def written(path, data):
                seen["bytes"].append(len(data))
                write(path, data)

            persist.Loader.commit, persist.atomic_write_file = counted, written
            try:
                answer = program(persist), seen["updates"], seen["bytes"]
            except Exception as error:
                answer = type(error).__name__
            out.write_bytes(pickle.dumps(answer))
            os._exit(0)
        os.waitpid(child, 0)
        return pickle.loads(out.read_bytes()) if out.exists() else None

    for program in PROGRAMS:
        with tempfile.TemporaryDirectory(dir="/dev/shm") as folder:
            if program is data_loader_stops:
                Path(folder, "repaired").touch()
            whole = attempt(program, folder)
        if isinstance(whole, str):
            print(json.dumps({"program": program.__name__, "without a crash": whole}))
            continue
        result, updates, sizes = whole
        outcome = {}
        moments = [(k, False) for k in range(1, updates + 1)] + [(updates, True)] * bool(updates)
        for k, before in moments:
            with tempfile.TemporaryDirectory(dir="/dev/shm") as folder:
                attempt(program, folder, k, before)
                Path(folder, "repaired").touch()
                again = attempt(program, folder)
            outcome["last, before the save" if before else k] = (
                again if isinstance(again, str) else "right" if again[0] == result else "wrong")
        print(json.dumps({"program": program.__name__, "largest save": max(sizes, default=0), "saves": len(sizes),
                          "not right": {k: v for k, v in outcome.items() if v != "right"}}))


if __name__ == "__main__":
    main(sys.argv[1] if sys.argv[1] == "--worker" else str(Path(sys.argv[1]).resolve()))
