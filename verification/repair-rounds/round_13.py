"""Round 13: a loop that swaps the items of a list, takes parts of an input with gaps, or keeps the keys or values of a dict.

The first five programs come from the check of the repairs of the original Pythia."""
import collections

import numpy as np


def swap_in_nested_loop(x, y, steps, rate, batch, seed):
    c, d = [1], [2]
    total = 0
    for e in range(3):
        rows = [c, d]
        for i in range(4):  # saved here
            rows[0] = c
            rows[1] = d
            total = total * 3 + c[0] + i
            rows[0] = d
            rows[1] = c
    return total


def swap_in_branch(x, y, steps, rate, batch, seed):
    c, d = [1], [2]
    rows = [c, d]
    total = 0
    for step in range(steps):
        rows[0] = c
        rows[1] = d
        total = total * 3 + c[0] + step
        if step % 2 == 0:
            c = rows[0]
            total = total + 1
            continue
        rows[0] = d
        rows[1] = c
    return total


def every_second_row_input(x, y, steps, rate, batch, seed, table):
    score = 0.0
    for r in range(3):
        part = table[0:2]
        for s in range(4):  # saved here
            part[:] = s
            score = score * 0.5 + table.sum()
            part = table[0:2]
    return score


def dict_keys_in_nested_loop(x, y, steps, rate, batch, seed):
    d = {1: 2, 3: 4}
    total = 0
    for e in range(3):
        ks = d.keys()
        for i in range(4):  # saved here
            for k in ks:
                total += k + i
            ks = d.keys()
    return total


def dict_keys_in_branch(x, y, steps, rate, batch, seed):
    d = {1: 2, 3: 4}
    ks = d.keys()
    total = 0
    for step in range(steps):
        for k in ks:
            total += k
        if step % 2 == 0:
            ks = d.keys()
        else:
            total += 1
    return total


def swap_names(x, y, steps, rate, batch, seed):
    old, new = np.zeros(12), np.ones(12)
    for step in range(steps):
        new[:] = old - rate * x[step] * (x[step] @ old - y[step])
        old, new = new, old
    return old, new


def swap_names_in_list(x, y, steps, rate, batch, seed):
    old, new = np.zeros(12), np.ones(12)
    pair = [old, new]
    for step in range(steps):
        pair[1][:] = pair[0] - rate * x[step] * (x[step] @ pair[0] - y[step])
        pair[0], pair[1] = pair[1], pair[0]
    return old, new, pair[0] is old


def swap_inputs(x, y, steps, rate, batch, seed, u, v):
    pair = [u, v]
    for step in range(steps):
        pair[0][step % 3] += step
        pair.reverse()
        if step % 3 == 0:
            u, v = v, u
    u[0] = 50
    return pair, u, v


def swap_input_items(x, y, steps, rate, batch, seed, u, v):
    rows = [u, v, [u, v]]
    for step in range(steps):
        rows[2][0], rows[2][1] = rows[2][1], rows[2][0]
        rows[0], rows[1] = rows[1], rows[0]
        rows[2][0][0] += step * rows[0][1]
    return rows, u, v


def rotate_three(x, y, steps, rate, batch, seed):
    rows = [np.full(2, float(k)) for k in range(3)]
    first = rows[0]
    for step in range(steps):
        rows = rows[1:] + rows[:1]
        rows[0] += step * rows[1]
    first[0] = 100
    return rows, first


def swap_dict_values(x, y, steps, rate, batch, seed, u, v):
    d = {"a": u, "b": v}
    for step in range(steps):
        d["a"], d["b"] = d["b"], d["a"]
        d["a"][0] += step
    u[1] = 9
    return d["a"], d["b"]


def swap_attributes(x, y, steps, rate, batch, seed, box):
    for step in range(steps):
        box.a, box.b = box.b, box.a
        box.a[0] += step * box.b[0] + 1
    return box.a, box.b, box.first


def swap_rows_of_array(x, y, steps, rate, batch, seed, table):
    top, low = table[0], table[1]
    for step in range(steps):
        top, low = low, top
        top += step * low
    table[0] = 5
    return top.copy(), low.copy(), table.copy()


def nested_swap_named(x, y, steps, rate, batch, seed):
    a, b = np.zeros(12), np.ones(12)
    for epoch in range(3):
        pair = (a, b)
        for i in range(5):  # saved here
            a, b = b, a
            a += rate * x[i] * (y[i] - x[i] @ b)
        pair[0][0] += 1
    return a, b, pair


def keys_after_change(x, y, steps, rate, batch, seed):
    d = {"start": 1}
    ks = d.keys()
    for step in range(steps):
        if step % 3 == 0:
            ks = d.keys()
        d[step] = step
    d["end"] = 2
    return list(ks), d


def values_of_two(x, y, steps, rate, batch, seed):
    d, e = {"a": 1.0}, {"a": 5.0}
    vs = d.values()
    total = 0.0
    for step in range(steps):
        d["a"] = d["a"] * 0.5 + step
        vs = e.values() if step % 2 else d.values()
        total += sum(vs)
        e["a"] += 1
    d["a"] = 100
    e["b"] = 200
    return total, list(vs)


def items_of_input(x, y, steps, rate, batch, seed, d):
    pairs = d.items()
    for step in range(steps):
        d["w"] = d["w"] - rate * x[step] * (x[step] @ d["w"] - y[step])
        if step == 4:
            pairs = d.items()
    d["z"] = 1
    return [(k, v) for k, v in pairs]


def view_is_input(x, y, steps, rate, batch, seed, d, vs):
    total = 0.0
    for step in range(steps):
        for v in vs:
            v += step
        total += sum(float(v.sum()) for v in vs)
    d["z"] = np.ones(1)
    return total, list(vs)


def ordered_values(x, y, steps, rate, batch, seed):
    d = collections.OrderedDict(a=np.zeros(3), b=np.ones(3))
    group = [d.values(), d.items()]
    for step in range(steps):
        for v in group[0]:
            v += step
        d.move_to_end("a" if step % 2 else "b")
        d[step % 3] = np.full(3, step)
        group = [d.values(), d.items()]
    d["end"] = np.ones(3)
    return list(group[0]), list(group[1])


def counter_keys(x, y, steps, rate, batch, seed):
    d = collections.Counter()
    seen = d.keys()
    for step in range(steps):
        d[int(y[step])] += 1
        seen = d.keys() if step % 4 == 0 else seen
    d[9] = 1
    return sorted(seen), d


def views_in_object(x, y, steps, rate, batch, seed, box):
    for step in range(steps):
        box.d[step] = step * rate
        box.view = box.d.values()
    box.d["end"] = 1
    return list(box.view), len(box.d)


class Box:
    pass


def parameters(x, y, steps, rate, batch, seed):
    d = {"w": np.zeros(12), "b": np.zeros(1)}
    params = d.values()
    for step in range(steps):
        w, b = params
        error = x[step] @ w + b[0] - y[step]
        for p, g in zip(params, (error * x[step], error)):
            p -= rate * g
    return d


def make_every_second_row_input(x, y, seed):
    return (np.zeros((6, 8))[::2],)


def make_swap_rows_of_array(x, y, seed):
    return (np.arange(12.0).reshape(4, 3)[::2],)


def make_swap_inputs(x, y, seed):
    return np.arange(3.0), np.ones(3)


make_swap_input_items = make_swap_dict_values = make_swap_inputs


def make_swap_attributes(x, y, seed):
    box = Box()
    box.a, box.b = np.arange(3.0), np.ones(3)
    box.first = box.a
    return (box,)


def make_items_of_input(x, y, seed):
    return ({"w": np.zeros(12)},)


def make_view_is_input(x, y, seed):
    d = {"a": np.zeros(2), "b": np.ones(2)}
    return d, d.values()


def make_views_in_object(x, y, seed):
    box = Box()
    box.d = {}
    return (box,)
