"""The code added by the three fixes. The crash tests are in pythia-fixed-tests."""

import collections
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


def named(*changed: bool) -> dict[str, bool]:
    return {f"v{n}": value for n, value in enumerate(changed)}


def restart(before: dict, args: tuple, added: dict, shared: bool, after: dict):
    """Save `args` in a process whose loop started with `before`; read it where it starts with `after`."""
    start = links.StartObjects(before)
    data = links.dumps(start, 3, args, iter([7, 8]), added, shared)
    i, values, iterator = links.load(io.BytesIO(data), after, added, shared)
    assert (i, list(iterator)) == (3, [7, 8])
    return values


@pytest.mark.parametrize("shared", [False, True])
def test_input_is_saved_as_a_link(shared):
    before, after = ({"x": np.zeros(10**6)} for _ in range(2))
    [total, b] = restart(before, (5, before["x"]), named(False), shared, after)
    assert total == 5 and b is after["x"]
    start = links.StartObjects(before)
    assert len(links.dumps(start, 0, (before["x"],), None, named(False), shared)) < 200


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
    [b] = restart(before, (b,), named(changed), False, after)
    assert np.array_equal(b, expected)
    after["x"][:] = 100 + np.arange(12).reshape(3, 4)
    if np.shares_memory(part(before["x"]), before["x"]):
        assert np.array_equal(b, part(after["x"]))


def test_changed_content_is_written_back():
    before, after = ({"a": [1, 2], "d": {"k": [3]}, "x": [[4], [5]]} for _ in range(2))
    before["a"].append(9)
    before["d"]["k"].append(9)
    args = before["a"], before["d"], before["x"][1]
    a, d, item = restart(before, args, named(True, True, False), False, after)
    assert a is after["a"] and a == [1, 2, 9]
    assert d is after["d"] and d == {"k": [3, 9]}
    assert item is after["x"][1]


def test_new_objects_and_sharing():
    before, after = ({"x": np.zeros(3)} for _ in range(2))
    new = np.arange(3.0)
    first, second = restart(before, (new, new), named(False), True, after)
    assert first is second and np.array_equal(first, new)
    [pair] = restart(before, ([before["x"], new],), named(False), False, after)
    assert pair[0] is after["x"] and np.array_equal(pair[1], new)


def test_a_list_that_contains_itself():
    before, after = ({"a": [1]} for _ in range(2))
    before["a"].append(before["a"])
    [a] = restart(before, (before["a"],), named(True), False, after)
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
    data = links.dumps(start, 0, args, None, named(True, True, True), False)
    assert len(data) < 500
    part, item, x = links.load(io.BytesIO(data), after, named(True, True, True), False)[
        1
    ]
    assert x is after["x"] and item is x[1] and item == [1]
    after["b"][1] = 7
    assert part[0] == 7 and after["b"][0] == 0
    # A local array keeps its content.
    data = links.dumps(start, 0, (before["a"],), None, named(True), False)
    [a] = links.load(io.BytesIO(data), after, named(True), False)[1]
    assert a is after["a"] and a[0] == 5


def test_links_are_followed_before_anything_changes():
    def env():
        c, d = [1], [2]
        return {"rows": [c, d], "c": c}

    before, after = env(), env()
    start = links.StartObjects(before)
    before["rows"].reverse()
    old = after["rows"][:]
    args = before["rows"], before["rows"][0]
    data = links.dumps(start, 0, args, None, named(True, False), False)
    rows, first = links.load(io.BytesIO(data), after, named(True, False), False)[1]
    assert rows is after["rows"] and rows[0] is old[1] and rows[1] is old[0]
    assert first is old[1]


@pytest.mark.parametrize(
    "layout",
    [
        lambda: np.arange(48.0).reshape(6, 8)[::2],
        lambda: np.arange(48.0).reshape(6, 8)[::-2, ::-1],
        lambda: np.arange(48.0).reshape(6, 8)[:, 1:3],
        lambda: np.arange(12).astype(object).reshape(3, 4)[:, ::2],
        lambda: np.lib.stride_tricks.as_strided(np.arange(9.0), (3, 2), (16, 8)),
        lambda: np.arange(12.0).reshape(3, 4).view(np.matrix),
    ],
)
def test_part_of_any_layout(layout):
    before, after = {"x": layout()}, {"x": layout()}
    for _ in range(2):  # the second time, the parts themselves come from a restart
        parts = before["x"][1:], before["x"][::-1], before["x"][0:2, 1:]
        restored = restart(before, parts, named(False, False, False), False, after)
        for part, expected in zip(restored, parts):
            assert type(part) is type(expected) and np.array_equal(part, expected)
            assert np.shares_memory(part, after["x"])
        restored[0][0, 1] = 99
        assert after["x"][1, 1] == 99
        before, after = after, {"x": layout()}
        after["x"][...] = before["x"]


def test_new_arrays_that_share_memory():
    before = {"x": np.zeros(3)}
    new = np.arange(1000.0)
    args = new[10:20], [new[15:25]], new[12:14]
    a, [b], c = restart(before, args, named(True, True, True), False, before)
    assert np.array_equal(a, args[0]) and np.array_equal(b, args[1][0])
    a[5] = c[0] = 7
    assert b[0] == 7 and a[2] == 7


def test_views_of_a_dict():
    before, after = {"d": {1: 2}}, {"d": {1: 2}}
    args = before["d"].keys(), before["d"].values()
    keys, values = restart(before, args, named(True, False), False, after)
    after["d"][3] = 4
    assert list(keys) == [1, 3] and list(values) == [2, 4]


class Unknown:
    pass


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize(
    "make",
    [
        lambda env: lambda: 3,
        lambda env: env["masked"][1:],
        lambda env: [np.ones(2), Unknown()],
        lambda env: collections.OrderedDict(a=1).keys(),
        lambda env: np.random.default_rng(1),
        lambda env: np.frombuffer(env["bytes"], dtype="u1"),
        lambda env: [env["x"].append],
        lambda env: env["changed_shape"],
    ],
)
def test_not_safe_means_nothing_is_added(make, shared):
    def env():
        return {
            "masked": np.ma.masked_array(np.zeros(4)),
            "bytes": bytearray(8),
            "x": [0],
            "changed_shape": np.zeros(6),
            "f": "start",
        }

    before, after = env(), env()
    start = links.StartObjects(before)
    before["changed_shape"].shape = 2, 3
    added = {"x": True, "f": False, "g": True}
    args = 5, [1], make(before), [2]
    data = links.dumps(start, 4, args, iter([6]), added, shared)
    i, values, iterator = links.load(io.BytesIO(data), after, added, shared, "no")
    assert (i, values, list(iterator)) == (4, (5, [0], "start", "no"), [6])
    assert values[1] is after["x"]


def test_long_inputs_are_not_listed():
    many = [[n] for n in range(links.LIMIT * 3)]
    before = {"x": many, "a": [1]}
    start = links.StartObjects(before, inputs=("x",))
    assert not start.complete and len(start.found) <= links.LIMIT + 3
    added = {"b": False}

    def save(value):
        data = links.dumps(start, 0, (value,), None, added, False)
        return links.load(io.BytesIO(data), {**before, "b": "start"}, added, False)[1]

    assert save(7) == (7,)
    assert save(many)[0] is many and save(before["a"])[0] is before["a"]
    assert save(many[0])[0] is many[0]
    assert save(many[-1]) == ("start",)  # it could be anywhere in `x`
    assert links.StartObjects({"x": list(range(5000))}).complete


def test_restored_arrays_can_be_saved_again():
    env = {"w": np.zeros(3)}
    for n in range(50):  # new arrays often get the address of an old one
        start = links.StartObjects(env)
        env["w"] = env["w"] + 1
        [w] = restart_from(start, (env["w"],), named(False), env)
        assert w[0] == n + 1
        env["w"] = w


def restart_from(start, args, added, after):
    data = links.dumps(start, 0, args, None, added, False)
    return links.load(io.BytesIO(data), after, added, False, "missing")[1]


INNER = """
def run(n: int) -> int:
    total = 0
    step = 1
    for r in range(2):
        step = 1
        for i in range(n):  # type: int
            total = total * 3 + step
            step = i + 2
    return total
"""

AFTER = """
def run(n: int) -> int:
    total = 0
    last = 0
    for r in range(2):
        for i in range(n):  # type: int
            total = total * 3 + i
            last = total + i
    return total + last
"""

INPUT = """
def run(x: list[int]) -> int:
    total = 0
    for i in range(4):  # type: int
        total = total * 3 + x[0]
        x[0] = i
    return total
"""


ONE_WAY = """
def run(n: int) -> int:
    total = 0
    last = 0
    for i in range(n):  # type: int
        total = total * 3 + last
        if i == 1:
            last = i + 5
        else:
            total = total + i
    return total + last
"""

INPUT_AFTER = """
def run(x: list[int]) -> int:
    last = 0
    for i in range(4):  # type: int
        last = i + 2
        x[0] = i
    return last
"""


@pytest.mark.parametrize(
    "text, fixes, keeps_last",
    [
        (INNER, {1}, True),  # `step` is missing: only fix 2 saves it
        (INNER, {1, 2}, False),
        (AFTER, {1}, False),
        (INPUT, {1}, True),  # inputs are never saved
        (INPUT, {1, 2, 3}, True),
        (INNER, set(), False),  # no option without fix 1
        (ONE_WAY, {1}, True),  # only one branch changes `last`: it may be right
        (ONE_WAY, {1, 2, 3}, False),
        (INPUT_AFTER, {1}, True),  # incomplete: always as in the original
    ],
)
def test_fix_1_only_repeats_from_a_complete_save(
    tmp_path, monkeypatch, text, fixes, keeps_last
):
    code = transformed(tmp_path, monkeypatch, text, fixes)
    assert ("keep_last=True" in code) == keeps_last


def transformed(folder, monkeypatch, text, fixes):
    from pythia import analysis, ast_transform

    for module in (analysis, ast_transform):
        monkeypatch.setattr(module, "FIXES", frozenset(fixes))
    path = folder / "program.py"
    path.write_text(text)
    return analysis.analyze_and_transform(path, "run", simplify=False)


BUFFER = """
def run(x: list[int], y: list[int]) -> int:
    total = 0
    last = 0
    for r in range(2):
        p = y
        for i in range(3):  # type: int
            x[0] = i + 7
            total = total * 3 + p[0]
            last = total + i
            p = x
    return total + last
"""


def test_a_kept_last_save_has_what_the_code_after_the_loop_needs(tmp_path, monkeypatch):
    code = transformed(tmp_path, monkeypatch, BUFFER, {1, 2, 3})
    [saved] = [s for s in code.splitlines() if "transaction.commit(" in s]
    assert "keep_last=True" in code
    assert "last" in saved and "p" in saved.split("commit")[1]


# The number of saves in three updates: if nothing can be added, and otherwise.
@pytest.mark.parametrize(
    "keep_last, unsafe, normal", [(None, 3, 2), (True, 3, 3), (False, 2, 2)]
)
@pytest.mark.parametrize("safe", [True, False])
def test_last_save_is_kept_if_nothing_was_added(
    tmp_path, monkeypatch, keep_last, unsafe, normal, safe
):
    monkeypatch.setattr(persist, "FIXES", frozenset({1, 2, 3}))
    monkeypatch.setattr(persist, "STEP_VALUE", 1)
    monkeypatch.setattr(persist.tempfile, "tempdir", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    program = tmp_path / "program.py"
    program.write_text("")
    written = []
    monkeypatch.setattr(persist, "atomic_write_file", lambda _, d: written.append(d))
    loader = persist.Loader(
        program, {"a": [1]}, added={"b": False}, shared=False, keep_last=keep_last
    )
    for i in loader.iterate(range(3)):
        loader.commit(i, 5 if safe else Unknown())
    assert len(written) == (normal if safe else unsafe)
    assert all(d.startswith(links.NOTHING_ADDED) != safe for d in written)


def loop(body: str, before: str = "", types: str = "x: list[list[int]]") -> str:
    lines = [*filter(None, before.split("; ")), "for i in range(4):  # type: int"]
    lines += ["    " + line for line in [*body.split("; "), "t = t + 1"]]
    text = "".join(f"    {line}\n" for line in ["t = 0", *lines, "return t"])
    return f"import numpy as np\n\n\ndef run({types}) -> int:\n{text}"


ARRAY = "x: np.ndarray"


@pytest.mark.parametrize(
    "text, changes_input",
    [
        (loop("x[0].append(i)"), True),
        (loop("r = x[0]; r[0] = i"), True),
        (loop("p[0][0] = i", "p = [x[0]]"), True),
        (loop("p = x[0:2]; p[:] = i", types=ARRAY), True),
        (loop("p = x[0:4]; q = p[0:2]; q[:] = i", types=ARRAY), True),
        (loop("p = x.T; p[0] = i", types=ARRAY), True),
        (loop("p = x.reshape(2, 3); p[0] = i", types=ARRAY), True),
        (loop("p.append(i)", "p = [1]"), False),
        (loop("p[i] = i", "p = {1: 2}"), False),
        (loop("p = [i]; p.append(3)"), False),
        (loop("p[0] = i", "p = np.zeros(3)", ARRAY), False),
        (loop("p[0] = x[0]", "p = [1]", "x: list[int]"), False),
    ],
)
def test_writes_into_an_input_are_found(tmp_path, monkeypatch, text, changes_input):
    code = transformed(tmp_path, monkeypatch, text, {1})
    assert ("keep_last=True" in code) == changes_input


@pytest.mark.parametrize("make", [lambda: {1: 2, 3: 4}, lambda: enumerate(ITEMS)])
def test_saves_are_as_small_as_without_fix_1(tmp_path, monkeypatch, make):
    monkeypatch.setattr(persist, "STEP_VALUE", 1)
    monkeypatch.setattr(persist.tempfile, "tempdir", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "program.py").write_text("")
    sizes = {}
    for fixes in ((), (1,)):
        written = sizes[fixes] = []
        monkeypatch.setattr(persist, "FIXES", frozenset(fixes))
        monkeypatch.setattr(
            persist, "atomic_write_file", lambda _, d: written.append(len(d))
        )
        loader = persist.Loader(tmp_path / "program.py", {})
        for _ in loader.iterate(make()):
            loader.commit(1)
    assert sizes[(1,)] == sizes[()][:-1]


VIEW = """
import numpy as np
def run(x: np.ndarray, n: int) -> float:
    t = 0.0
    {}
    for i in range(n):  # type: int
        t = t * 0.5
        {}
    return t
"""


@pytest.mark.parametrize(
    "before, body, separated",
    [
        ("d = {1: 2}; v = d.values()", "d[1] = i; t = t + len(d)", False),
        (
            "d = {1: 2}; v = d.values()",
            "d[1] = i; k = [j for j in v]; t = t + len(k)",
            True,
        ),
        ("p = np.zeros(3); q = p[0:2]", "p[0] = i; t = t + q.sum()", True),
        ("p = np.zeros(3); q = p[0:2]", "q[0] = i; t = t + p.sum()", True),
        ("p = np.zeros(3); q = np.ones(3)", "p[0] = i; t = t + q.sum()", False),
        ("p = [1]; q = [2]", "p.append(i); t = t + len(q)", False),
    ],
)
def test_views_of_changed_objects_are_found(
    tmp_path, monkeypatch, before, body, separated
):
    text = VIEW.format(
        "\n    ".join(before.split("; ")), "\n        ".join(body.split("; "))
    )
    code = transformed(tmp_path, monkeypatch, text, {1})
    assert ("keep_last=True" in code) == separated
