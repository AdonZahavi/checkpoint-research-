"""The code added by the three fixes. The crash tests are in pythia-fixed-tests."""

import io
import pickle
import weakref

import numpy as np
import pytest

from checkpoint import links, persist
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


def restart(before: dict, args: tuple, added: tuple, shared: bool, after: dict):
    """Save `args` in a process whose loop started with `before`; read it where it starts with `after`."""
    start = links.StartObjects(before)
    data = links.dumps(start, 3, args, iter([7, 8]), added, shared)
    i, values, iterator = links.load(io.BytesIO(data), after, added, shared)
    assert (i, list(iterator)) == (3, [7, 8])
    return values


@pytest.mark.parametrize("shared", [False, True])
def test_input_is_saved_as_a_link(shared):
    before, after = ({"x": np.zeros(10**6)} for _ in range(2))
    [total, b] = restart(before, (5, before["x"]), (False,), shared, after)
    assert total == 5 and b is after["x"]
    start = links.StartObjects(before)
    assert len(links.dumps(start, 0, (before["x"],), None, (False,), shared)) < 200


@pytest.mark.parametrize(
    "part",
    [
        lambda x: x[:],
        lambda x: x[1:],
        lambda x: x[::-1],
        lambda x: x[1:, ::2],
        lambda x: x.T,
        lambda x: x[2],
        lambda x: x[1:][1:],
        lambda x: x.reshape(-1)[3:7],
    ],
)
@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("changed", [False, True])
def test_part_of_an_input_stays_a_part(part, order, changed):
    before, after = ({"x": np.arange(12.0).reshape(3, 4).copy(order)} for _ in range(2))
    b = part(before["x"])
    if changed:
        b[...] = -b
    expected = b.copy()
    [b] = restart(before, (b,), (changed,), False, after)
    assert np.array_equal(b, expected)
    after["x"][:] = 100 + np.arange(12).reshape(3, 4)
    if np.shares_memory(part(before["x"]), before["x"]):
        assert np.array_equal(b, part(after["x"]))


def test_changed_content_is_written_back():
    before, after = ({"a": [1, 2], "d": {"k": [3]}, "x": [[4], [5]]} for _ in range(2))
    before["a"].append(9)
    before["d"]["k"].append(9)
    args = before["a"], before["d"], before["x"][1]
    a, d, item = restart(before, args, (True, True, False), False, after)
    assert a is after["a"] and a == [1, 2, 9]
    assert d is after["d"] and d == {"k": [3, 9]}
    assert item is after["x"][1]


def test_new_objects_and_sharing():
    before, after = ({"x": np.zeros(3)} for _ in range(2))
    new = np.arange(3.0)
    first, second = restart(before, (new, new), (False,), True, after)
    assert first is second and np.array_equal(first, new)
    [pair] = restart(before, ([before["x"], new],), (False,), False, after)
    assert pair[0] is after["x"] and np.array_equal(pair[1], new)


def test_a_list_that_contains_itself():
    before, after = ({"a": [1]} for _ in range(2))
    before["a"].append(before["a"])
    [a] = restart(before, (before["a"],), (True,), False, after)
    assert a is after["a"] and a[1] is a


def test_replaced_array_is_not_kept_in_memory():
    env = {"w": np.zeros(3)}
    links.StartObjects(env)
    start, gone = links.StartObjects(env), weakref.ref(env["w"])
    del env["w"]
    assert gone() is None and start.found


def test_content_of_an_input_is_not_saved():
    def env():
        inner = np.zeros(1000)
        return {"b": inner, "x": [inner, [1]], "a": np.zeros(1000)}

    before, after = env(), env()
    start = links.StartObjects(before, inputs=("x",))
    before["a"][0] = before["b"][0] = 5
    before["x"][1].append(9)
    args = before["b"][1:], before["x"][1], before["x"]
    data = links.dumps(start, 0, args, None, (True,) * 3, False)
    assert len(data) < 500
    part, item, x = links.load(io.BytesIO(data), after, (True,) * 3, False)[1]
    assert x is after["x"] and item is x[1] and item == [1]
    after["b"][1] = 7
    assert part[0] == 7 and after["b"][0] == 0
    # A local array keeps its content.
    data = links.dumps(start, 0, (before["a"],), None, (True,), False)
    [a] = links.load(io.BytesIO(data), after, (True,), False)[1]
    assert a is after["a"] and a[0] == 5
