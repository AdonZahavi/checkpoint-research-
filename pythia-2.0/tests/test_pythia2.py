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
from pythia2 import blocks  # noqa: E402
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
from pythia2 import {runtime} as persist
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


@pytest.mark.parametrize("runtime", ["persist", "blocks"])
@pytest.mark.parametrize("model", PROGRAMS)
def test_killed_process_recovers(model, runtime, tmp_path):
    """SIGKILL in a real process: in the middle, and after the last checkpoint."""
    source, steps, weights = PROGRAMS[model]
    program = tmp_path / "program.py"
    program.write_text(instrument(ROOT / source, weights, runtime=runtime))
    worker = tmp_path / "worker.py"
    worker.write_text(WORKER.format(two=str(HERE.parent), exp=str(HERE.parent / "experiment"), runtime=runtime))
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
            assert "exact recovery" in done.stderr or ", 0 of" in done.stderr
            for a, b in zip(got, expected, strict=True):
                np.testing.assert_array_equal(a, b, strict=True)
        else:
            assert "APPROXIMATE" in done.stderr or "recovery at checkpoint" in done.stderr
        assert not list(folder.glob("pythia2-*/*"))


@pytest.mark.parametrize("model", PROGRAMS)
def test_exact_rival_returns_the_identical_model(model, tmp_path):
    """Saving everything every second update: a crash between saves repeats one update."""
    source, steps, weights = PROGRAMS[model]
    program = tmp_path / "program.py"
    program.write_text(instrument(ROOT / source, weights))
    worker = tmp_path / "worker.py"
    worker.write_text(WORKER.format(two=str(HERE.parent), exp=str(HERE.parent / "experiment"), runtime="persist"))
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


def test_block_probability_is_the_average_of_its_weights():
    rng = np.random.default_rng(3)
    before = [rng.normal(size=n).astype(np.float32) for n in (2500, 7)]
    after = [a + np.float32(0.02) * rng.normal(size=a.size).astype(np.float32) ** 3 for a in before]
    single = Chooser(Settings(), [2500, 7])
    single.start(np.concatenate(before))
    single.choose(0, np.concatenate(after))
    block = blocks.BlockChooser(Settings(), [2500, 7])
    block.start(before)
    assert block.choose(0, after) is None
    p = single.probability
    np.testing.assert_allclose(block.probability, [p[:1024].mean(), p[1024:2048].mean(), p[2048:2500].mean(),
                                                   p[2500:].mean()], rtol=1e-5)
    assert block.spread(np.array([True, False, False, True])).sum() == 1024 + 7


def block_run(count, weights, crash=None, monkeypatch=None):
    """Checkpoints of two weights with a momentum; `crash` = (checkpoint, blocks written before it fails)."""
    loader = blocks.Loader(__file__, {}, names=["w", "m", "b", "n", "i"], weights={"w": ["m"], "b": ["n"]})
    real, done = os.pwritev, [0]
    def broken(*args):
        if loader.index == crash[0]:
            if done[0] == crash[1]:
                raise KeyboardInterrupt
            done[0] += 1
        return real(*args)
    if crash:
        monkeypatch.setattr(os, "pwritev", broken)
    for i in loader.iterate(range(count)):
        loader.commit(*weights(i), i)
        yield loader


def block_weights(i):
    """Every element holds the number of its checkpoint, so its age can be read back."""
    return tuple(np.full(shape, float(i + 1) + part) for shape in ((50, 60), (9,)) for part in (0, 0.5))


def test_blocks_restore_what_was_last_written(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHIA2_DIR", str(tmp_path))
    monkeypatch.setenv("PYTHIA2", '{"every": 50, "high": 0.5}')
    for loader in block_run(100, block_weights):
        if loader.index == 30:
            break
    again = blocks.Loader(__file__, {}, names=loader.names, weights=loader.weights)
    w, m, b, n, i = again.restored
    age = np.concatenate([w.ravel(), b]) - 1
    np.testing.assert_array_equal(age, again.chooser.spread(np.ones(4, bool)) * np.repeat(loader.source, [1024, 1024, 952, 9]))
    np.testing.assert_array_equal(m, w + 0.5)
    np.testing.assert_array_equal(n, b + 0.5)
    assert i == 30 and again.report["older"] == (age < 30).sum() and list(again.iterate(None)) == list(range(31, 100))


@pytest.mark.parametrize("written", [0, 1, 2, 3])
def test_crash_while_blocks_are_written(tmp_path, monkeypatch, written):
    """The restart uses the checkpoint before; blocks already written are one checkpoint newer."""
    monkeypatch.setenv("PYTHIA2_DIR", str(tmp_path))
    monkeypatch.setenv("PYTHIA2", '{"every": 5}')
    with pytest.raises(KeyboardInterrupt):
        for loader in block_run(20, block_weights, (10, written), monkeypatch):
            pass
    again = blocks.Loader(__file__, {}, names=loader.names, weights=loader.weights)
    ages = np.unique(np.concatenate([again.restored[0].ravel(), again.restored[2]]) - 1)
    assert again.index == again.restored[4] == 9
    assert ages.min() >= 5 and ages.max() == (10 if written else ages.max()) and ages.max() <= 10


def test_last_block_checkpoint_is_exact_and_a_torn_header_is_ignored(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHIA2_DIR", str(tmp_path))
    for loader in block_run(8, block_weights):
        pass
    again = blocks.Loader(__file__, {}, names=loader.names, weights=loader.weights)
    assert again.report == dict(checkpoint=7, weights=3009, older=0, oldest=0)
    for got, expected in zip(again.restored, block_weights(7)):
        np.testing.assert_array_equal(got, expected)
    raw = bytearray(loader.store.path.read_bytes())
    raw[blocks.PAGE + loader.store.count % 2 * loader.store.slot + 40] ^= 1
    loader.store.path.write_bytes(raw)
    assert blocks.Loader(__file__, {}, names=loader.names, weights=loader.weights).index == 6


def error_chooser(sizes, moves, square, block=4, every=4, limit=0.001):
    """After the warm-up of an ErrorChooser on arrays whose weights move by `moves` at every update."""
    c = blocks.ErrorChooser(Settings(rule="error", every=every, limit=limit, batch=2), sizes, block)
    w = [np.zeros(n, np.float32) for n in sizes]
    c.start(w)
    chosen = []
    for k in range(3 * every + 1):
        w = [a + np.float32(m) for a, m in zip(w, moves)]
        chosen.append(c.choose(k, w, [np.full(n, v, np.float32) for n, v in zip(sizes, square)]))
    return c, chosen


def test_error_rule_saves_everything_first_and_at_every_recalculation():
    _, chosen = error_chooser([8, 5], [0.01, 0.02], [1, 1])
    assert [k for k, mask in enumerate(chosen) if mask is None] == [0, 1, 2, 4, 8, 12]


def test_error_rule_has_no_minimum_and_meets_its_limit():
    """A still block is never saved. The others follow sensitivity x movement, up to the limit."""
    c, chosen = error_chooser([4, 4, 4], [0.0, 0.01, 0.04], [1.0, 4.0, 1.0], every=8, limit=0.01)
    p = c.probability
    assert p[0] == 0 and not any(mask[0] for mask in chosen if mask is not None)
    np.testing.assert_allclose(p[2] / p[1], 0.04 / (2 * 0.01), rtol=1e-5)
    damage = 4 * np.array([4 * 0.01 ** 2, 0.04 ** 2]) * (1 / p[1:] - 1)
    np.testing.assert_allclose(damage.sum(), 0.01, rtol=1e-4)


def test_error_rule_saves_less_as_weights_settle():
    shares = [error_chooser([64], [move], [1.0], every=8)[0].probability.mean() for move in (0.1, 0.01, 0.001)]
    damage = 64 * np.array([0.1, 0.01, 0.001]) ** 2
    np.testing.assert_allclose(shares, damage / (0.001 + damage), rtol=1e-3)


def test_error_rule_restarts_from_the_file(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHIA2_DIR", str(tmp_path))
    monkeypatch.setenv("PYTHIA2", '{"rule": "error", "every": 20, "square": 0}')
    def weights(i):
        return tuple(np.full(n, np.float32(x)) for n in (3000, 9) for x in (np.log(i + 1), 1e-6))
    for loader in block_run(50, weights):
        if loader.index == 33:
            break
    again = blocks.Loader(__file__, {}, names=loader.names, weights=loader.weights)
    age = np.exp(again.restored[0]) - 1
    np.testing.assert_allclose(age, np.repeat(loader.source[:3], [1024, 1024, 952]), rtol=1e-3)
    assert again.index == 33 and age.min() >= 20


def test_error_rule_needs_the_squared_gradient(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHIA2_DIR", str(tmp_path))
    monkeypatch.setenv("PYTHIA2", '{"rule": "error"}')
    with pytest.raises(ValueError, match="squared gradient"):
        blocks.Loader(__file__, {"w": np.ones(3)}, names=["w"], weights={"w": []})
