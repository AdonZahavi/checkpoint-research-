import os
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "experiment")]

from models import PROGRAMS, ROOT, case, datasets  # noqa: E402
from pythia2.choose import SKIP, Chooser, Settings  # noqa: E402
from pythia2.journal import FileStore, full_record, partial_record, replay, split  # noqa: E402
from pythia2.persist import Loader  # noqa: E402
from pythia2.transform import candidates, instrument  # noqa: E402


def chooser(weights, before, **settings):
    c = Chooser(Settings(**settings), [len(weights)])
    c.start(np.asarray(before, float))
    return c, c.choose(0, np.asarray(weights, float))


def test_probabilities_are_independent():
    """Two fast weights both get 90%; the settled one gets 10%."""
    c, first = chooser([1.5, 2.5, 3.0], [1.0, 2.0, 3.0])
    assert first is None
    np.testing.assert_allclose(c.probability, [0.9, 0.9, 0.1])


def test_probabilities_hold_until_the_recalculation():
    c, _ = chooser([1.5, 3.0], [1.0, 3.0], every=4)
    before = c.probability.copy()
    for i in (1, 2, 3):
        assert c.choose(i, np.array([1.5, 3.0 + i])) is not None
        np.testing.assert_array_equal(c.probability, before)
    assert c.choose(4, np.array([1.5, 7.0])) is None
    np.testing.assert_allclose(c.probability, [0.1, 0.9])


def test_measured_save_rate_matches_probability():
    c, _ = chooser([1.5, 3.0], [1.0, 3.0], every=10**6)
    rate = np.mean([c.choose(i, np.array([1.5, 3.0])) for i in range(1, 5001)], axis=0)
    np.testing.assert_allclose(rate, [0.9, 0.1], atol=0.02)


def test_draws_do_not_touch_the_training_generator():
    np.random.seed(5)
    expected = np.random.random(3)
    np.random.seed(5)
    c, _ = chooser([1.5], [1.0])
    c.choose(1, np.array([1.6]))
    np.testing.assert_array_equal(np.random.random(3), expected)


def test_undefined_movement_is_saved_not_skipped():
    c, _ = chooser([np.nan, 1.0], [1.0, 1.0])
    assert c.probability[0] == 0.9


def test_exact_rule_skips_between_saves():
    c, first = chooser([1.0], [0.0], rule="exact", every=3)
    assert first is None and [c.choose(i, np.ones(1)) for i in range(1, 5)] == [SKIP, SKIP, None, SKIP]


def test_skipped_weight_keeps_its_older_value():
    w = np.array([1.0, 2.0])
    records = [full_record(0, None, ["a"], [("w", (2,))], w, []),
               partial_record(1, None, ["b"], np.array([True, False]), np.array([1.5, 2.5]), [])]
    index, _, others, _, rows, source = replay(split(b"".join(records))[0])
    assert (index, others) == (1, ["b"])
    np.testing.assert_array_equal(rows, [[1.5, 2.0]])
    np.testing.assert_array_equal(source, [1, 0])


def test_cut_or_damaged_record_is_ignored(tmp_path):
    store = FileStore(tmp_path)
    first = full_record(0, None, [], [("w", (1,))], np.ones(1), [])
    second = partial_record(1, None, [], np.array([True]), np.zeros(1), [])
    store.write(first, True)
    for bad in [second[:n] for n in range(len(second))] + [second[:-1] + b"\x99"]:
        store.path.write_bytes(first + bad)
        assert len(store.load()) == 1
    store.path.write_bytes(first + second)
    assert len(store.load()) == 2


def test_wrong_weights_are_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHIA2_DIR", str(tmp_path))
    def commit(value, other=0):
        loader = Loader(__file__, {}, names=["w", "o"], weights={"w": []})
        next(iter(loader.iterate(range(3))))
        loader.commit(value, other)
    shared = np.ones(4)
    for bad in [(3,), (np.arange(3),), (shared, shared), (shared[:2], shared)]:
        with pytest.raises(TypeError):
            commit(*bad)


def test_every_checkpoint_is_exact_when_the_end_is_unknown(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHIA2_DIR", str(tmp_path))
    class Endless:
        def __iter__(self): return self
        def __next__(self): return 1
    Endless.__qualname__ = "Endless"
    monkeypatch.setattr(sys.modules[__name__], "Endless", Endless, raising=False)
    loader = Loader(__file__, {}, names=["w"], weights={"w": []})
    loader.iterate(Endless())
    for i in range(5):
        loader.commit(np.full(3, float(i)))
        np.testing.assert_array_equal(replay(loader.store.load())[4], np.full((1, 3), i))


@pytest.mark.parametrize("model", PROGRAMS)
def test_suggested_weights_are_the_confirmed_ones(model):
    source, _, weights = PROGRAMS[model]
    assert set(candidates(ROOT / source)[1]) == set(weights)


def test_a_loop_that_can_stop_early_is_refused(tmp_path):
    path = tmp_path / "early.py"
    path.write_text("import numpy as np\n\ndef run(w: np.ndarray, n: int) -> np.ndarray:\n"
                    "    for i in range(n):  # type: int\n        w = w - 0.1 * w\n"
                    "        if i == 3:\n            break\n    return w\n")
    with pytest.raises(ValueError, match="end early"):
        instrument(path, {"w": []})


WORKER = """
import os, signal, sys
import numpy as np
sys.path[:0] = [{two!r}, {exp!r}]
import importlib.util
from models import case
from pythia2 import persist
kill = int(sys.argv[4])
real = persist.Loader.commit
def commit(self, *a):
    real(self, *a)
    if self.index == kill:
        os.kill(os.getpid(), signal.SIGKILL)
persist.Loader.commit = commit
first = []
move = persist.Loader.move
def moved(self):
    first.append(self.index)
    np.savez("restored.npz", **dict(zip(self.names, self.restored)))
    return move(self)
persist.Loader.move = moved
spec = importlib.util.spec_from_file_location("k", sys.argv[1]); k = importlib.util.module_from_spec(spec); spec.loader.exec_module(k)
out = k.run(*case(sys.argv[2], sys.argv[3], 11)[0])
np.savez("out.npz", *(out if isinstance(out, tuple) else (out,)))
print(*first)
"""


@pytest.mark.parametrize("model", PROGRAMS)
def test_killed_process_recovers(model, tmp_path):
    """SIGKILL in a real process: in the middle, and after the last checkpoint."""
    source, steps, weights = PROGRAMS[model]
    program = tmp_path / "program.py"
    program.write_text(instrument(ROOT / source, weights))
    worker = tmp_path / "worker.py"
    worker.write_text(WORKER.format(two=str(HERE.parent), exp=str(HERE.parent / "experiment")))
    dataset = datasets(model)[0]
    plain = {}
    exec((ROOT / source).read_text(), plain)
    expected = plain["run"](*case(model, dataset, 11)[0])
    expected = expected if isinstance(expected, tuple) else (expected,)
    for kill in (steps // 2, steps - 1):
        folder = tmp_path / str(kill)
        folder.mkdir()
        env = dict(os.environ, PYTHIA2_DIR=str(folder), PYTHIA2='{"every": 5}')
        def go(at):
            return subprocess.run([sys.executable, str(worker), str(program), model, dataset, str(at)],
                                  cwd=folder, env=env, capture_output=True, text=True)
        assert go(kill).returncode == -signal.SIGKILL
        done = go(-5)
        assert done.returncode == 0, done.stderr
        assert done.stdout.split() == [str(kill)]
        with np.load(folder / "out.npz") as got:
            got = [got[k] for k in got.files]
        if kill == steps - 1:
            assert "exact recovery" in done.stderr
            for a, b in zip(got, expected, strict=True):
                np.testing.assert_array_equal(a, b, strict=True)
        else:
            assert "APPROXIMATE" in done.stderr or "exact recovery" in done.stderr
        assert not list(folder.glob("pythia2-*/journal.bin"))


@pytest.mark.parametrize("model", PROGRAMS)
def test_exact_rival_returns_the_identical_model(model, tmp_path):
    """Saving everything every second update: a crash between saves repeats one update."""
    source, steps, weights = PROGRAMS[model]
    program = tmp_path / "program.py"
    program.write_text(instrument(ROOT / source, weights))
    worker = tmp_path / "worker.py"
    worker.write_text(WORKER.format(two=str(HERE.parent), exp=str(HERE.parent / "experiment")))
    env = dict(os.environ, PYTHIA2_DIR=str(tmp_path), PYTHIA2='{"rule": "exact", "every": 2}')
    kill = steps // 2 + (steps // 2 + 1) % 2
    dataset = datasets(model)[0]
    def go(at):
        return subprocess.run([sys.executable, str(worker), str(program), model, dataset, str(at)],
                              cwd=tmp_path, env=env, capture_output=True, text=True)
    assert go(kill).returncode == -signal.SIGKILL
    done = go(-5)
    assert done.stdout.split() == [str(kill - 1)], done.stderr
    plain = {}
    exec((ROOT / source).read_text(), plain)
    expected = plain["run"](*case(model, dataset, 11)[0])
    with np.load(tmp_path / "out.npz") as got:
        for a, b in zip([got[k] for k in got.files], expected if isinstance(expected, tuple) else (expected,), strict=True):
            np.testing.assert_array_equal(a, b, strict=True)


def test_gap_saves_only_every_so_many_updates_and_the_last(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHIA2_DIR", str(tmp_path))
    monkeypatch.setenv("PYTHIA2", '{"rule": "all", "gap": 4}')
    loader = Loader(__file__, {}, names=["w"], weights={"w": []})
    for i in loader.iterate(range(11)):
        loader.commit(np.full(3, float(i)))
    assert [k for k, size in enumerate(loader.written) if size] == [0, 4, 8, 10]
    np.testing.assert_array_equal(replay(loader.store.load())[4], np.full((1, 3), 10.0))
