"""The code added by the three fixes. The crash tests are in pythia-fixed-tests."""

import pickle

import pytest

from checkpoint import persist
from pythia import graph_utils as gu
from pythia.tac import make_tac_cfg

ITEMS = [3, 1, 4, 1, 5]


@pytest.mark.parametrize(
    "make",
    [
        lambda: iter(range(5)),
        lambda: iter(range(2**70, 2**70 + 5)),
        lambda: iter(ITEMS),
        lambda: iter(tuple(ITEMS)),
        lambda: persist.Lookahead(iter({k: k for k in "abcde"})),
        lambda: persist.Lookahead(enumerate(ITEMS)),
        lambda: persist.Lookahead(zip(ITEMS, ITEMS)),
        lambda: persist.Lookahead(iter([None, 0, "", None, 0])),
    ],
)
def test_has_next_loses_no_item(make):
    expected = list(make())
    iterator, seen = make(), []
    while persist.has_next(iterator):
        assert persist.has_next(iterator)
        iterator = pickle.loads(pickle.dumps(iterator))  # a restart after every item
        seen.append(next(iterator))
    assert seen == expected
    with pytest.raises(StopIteration):
        next(iterator)


def updates(folder, monkeypatch, count, stop_after=None):
    """Sum of 0 .. count-1, optionally left after some updates as a crash would leave it."""
    monkeypatch.chdir(folder)
    monkeypatch.setattr(persist.tempfile, "tempdir", str(folder))
    program = folder / "program.py"
    program.write_text("")
    total = 0
    transaction = persist.Loader(program, {}).__enter__()
    if transaction:
        [total] = transaction.move()
    for i in transaction.iterate(range(count)):
        total += i
        transaction.commit(total)
        if i + 1 == stop_after:
            return None
    transaction.__exit__(None, None, None)
    assert not list(folder.glob("pythia-*/store.pickle"))
    return total


@pytest.mark.parametrize("fixes", [frozenset({1}), frozenset({1, 2, 3})])
@pytest.mark.parametrize("step", [1, 3])
@pytest.mark.parametrize("count", range(6))
def test_restart_after_any_update(tmp_path, monkeypatch, fixes, step, count):
    monkeypatch.setattr(persist, "FIXES", fixes)
    monkeypatch.setattr(persist, "STEP_VALUE", step)
    assert updates(tmp_path, monkeypatch, count) == sum(range(count))
    for stop in range(1, count + 1):
        assert updates(tmp_path, monkeypatch, count, stop) is None
        assert updates(tmp_path, monkeypatch, count) == sum(range(count))


def nested(n):
    total = 0
    for r in range(n):
        p = 1
        for i in range(n):
            total += p
            p *= 2
    return total


def branches(n):
    total = 0
    for i in range(n):
        if i == 1:
            continue
        if i == 2:
            total += 1
        else:
            total -= 1
    return total


def loop_heads(function):
    cfg = make_tac_cfg(function)
    return cfg, sorted(
        label
        for label, block in cfg.items()
        if any("next(" in str(ins) for ins in block)
    )


def test_find_body_entry_is_the_block_that_sets_the_loop_variable():
    for function in (nested, branches):
        cfg, heads = loop_heads(function)
        for head in heads:
            [first, *_] = cfg[gu.find_body_entry(cfg, head)]
            assert str(first).split(" = ")[0] in ("r", "i")


def test_find_loop_entry_of_the_original_can_return_the_exit():
    cfg, [outer, inner] = loop_heads(nested)
    assert gu.find_loop_entry(cfg, inner) == outer


def test_find_loop_ends():
    cfg, [head] = loop_heads(branches)
    assert len(gu.find_loop_ends(cfg, head)) > 1
    assert gu.find_loop_end(cfg, head) in gu.find_loop_ends(cfg, head)


def test_the_next_item_is_not_saved(tmp_path, monkeypatch):
    monkeypatch.setattr(persist, "FIXES", frozenset({1}))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(persist.tempfile, "tempdir", str(tmp_path))
    program = tmp_path / "program.py"
    program.write_text("")
    transaction = persist.Loader(program, {}).__enter__()
    for item in transaction.iterate(map(bytes, [10, 100_000, 10])):
        transaction.commit(len(item))
        if len(item) == 10:
            break
    assert transaction.filename.stat().st_size < 1000
    restarted = persist.Loader(program, {}).__enter__()
    assert [len(item) for item in restarted.iterate(())] == [100_000, 10]
