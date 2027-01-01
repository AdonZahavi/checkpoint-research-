"""Round 15: arrays of every kind of number, order and shape, because the checkpoint writes arrays in a shorter form now."""
import numpy as np


def facts(a):
    return a.dtype.str, a.shape, a.flags.c_contiguous, a.flags.f_contiguous, a.flags.writeable, a.flags.aligned


def every_kind_of_number(x, y, steps, rate, batch, seed):
    all_ = {k: np.arange(6).astype(k) for k in "? b B h H i I l L e f d g F D G >i4 <f4 >f8 S3 U4 M8[D] m8[s]".split()}
    for step in range(steps):
        for k, a in all_.items():
            all_[k] = np.roll(a, 1)
    return [all_[k] for k in all_], [facts(a) for a in all_.values()]


def every_shape(x, y, steps, rate, batch, seed):
    shapes = [(), (0,), (3, 0, 2), (1,), (1, 1, 1), (2, 3, 4), (5, 1)]
    arrays = [np.ones(s) for s in shapes]
    for step in range(steps):
        arrays = [np.asarray(a * 0.5 + step) for a in arrays]
    return arrays, [facts(a) for a in arrays]


def every_order(x, y, steps, rate, batch, seed):
    a, b, c = np.ones((3, 4)), np.ones((3, 4), order="F"), np.ones((6, 8))[::2, ::-2]
    for step in range(steps):
        a, b, c = a * 0.5 + step, np.asfortranarray(b * 0.5 + step), (np.arange(48.0).reshape(6, 8) + step)[::2, ::-2]
    return a, b, c, [facts(v) for v in (a, b)], a.ravel("K").sum(), b.ravel("K")[:3]


def read_only(x, y, steps, rate, batch, seed):
    w = np.zeros(4)
    for step in range(steps):
        w = w * 0.5 + step
        w.flags.writeable = False
    return w, facts(w)


def read_only_part(x, y, steps, rate, batch, seed):
    w = np.zeros(4)
    view = w[1:]
    for step in range(steps):
        w = w + step
        view = w[1:]
        view.flags.writeable = False
    w[:] = 7
    return w, view.copy(), facts(w), facts(view)


def same_array_many_times(x, y, steps, rate, batch, seed):
    w = np.zeros(4)
    group = [w, {"w": w}, (w, [w])]
    for step in range(steps):
        w = w + 1
        group = [w, {"w": w}, (w, [w])]
    w[0] = 50
    return group[0], group[1]["w"], group[2][0], group[2][1][0], group[0] is group[2][0]


def equal_but_separate(x, y, steps, rate, batch, seed):
    a, b = np.zeros(4), np.zeros(4)
    for step in range(steps):
        a, b = a + 1, b + 1
    a[0] = 50
    return a, b


def objects_with_arrays(x, y, steps, rate, batch, seed):
    table = np.empty(3, dtype=object)
    for step in range(steps):
        table[step % 3] = np.full(step + 1, step)
    return list(table)


def records_inside(x, y, steps, rate, batch, seed):
    t = np.zeros(3, dtype=[("a", "i4"), ("b", "f8", (2,))])
    for step in range(steps):
        t = t.copy()
        t["a"] += step
        t["b"][step % 3] = step
    return t["a"], t["b"], str(t.dtype)


def large(x, y, steps, rate, batch, seed):
    a, small = np.zeros((300, 400)), np.zeros(2)
    for step in range(steps):
        a = a * 0.9 + step
        small = small + a[0, :2]
    return a, small, facts(a)


def over_bytes(x, y, steps, rate, batch, seed):
    data = bytearray(32)
    a = np.frombuffer(data)
    for step in range(steps):
        data = bytearray(32)
        a = np.frombuffer(data)
        a[step % 4] = step
    return a, facts(a)


def parts_and_whole(x, y, steps, rate, batch, seed):
    a = np.zeros((4, 4), order="F")
    d, t, row = a[::2], a.T, a[1]
    for step in range(steps):
        a = np.asfortranarray(a * 0.5 + step)
        d, t, row = a[::2], a.T, a[1]
        row += 1
    a[:] = np.arange(16.0).reshape(4, 4)
    return d.copy(), t.copy(), row.copy(), a


def parts_without_whole(x, y, steps, rate, batch, seed):
    left, right = np.zeros(3), np.zeros(3)
    for step in range(steps):
        whole = np.arange(6.0) + left[0] + right[2]
        left, right = whole[:4], whole[2:]
        left += 1
    left[2] = 99
    return left.copy(), right.copy()


def generators(x, y, steps, rate, batch, seed):
    a, b = np.random.RandomState(1), np.random.default_rng(2)
    total = []
    for step in range(steps):
        total.append(a.normal() + b.normal())
        np.random.shuffle(total)
    return total, a.normal(), b.normal()


def sliced_bool_mask(x, y, steps, rate, batch, seed):
    keep = np.ones(48, bool)
    for step in range(steps):
        keep = keep & (x[:, step] > -1.5)
    return keep, x[keep].sum()


def scalars(x, y, steps, rate, batch, seed):
    a, b, c = np.float32(1), np.int8(3), np.bool_(True)
    for step in range(steps):
        a, b, c = np.float32(a * 0.5 + step), np.int8(b + 1), ~c
    return a, b, c, type(a).__name__, type(b).__name__


def input_of_every_order(x, y, steps, rate, batch, seed, f, gaps):
    for step in range(steps):
        f[step % 3] += step
        gaps[step % 3] = f[step % 3, :2]
    return f, gaps.copy(), facts(f), facts(gaps)


def make_input_of_every_order(x, y, seed):
    return np.ones((3, 4), order="F"), np.ones((6, 4))[::2, ::2]
