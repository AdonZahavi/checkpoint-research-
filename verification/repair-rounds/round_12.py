"""Round 12: in one branch of the loop, `b` gets the same object as another name, or a part of it. The object is changed after the loop."""
import numpy as np


def input_view(x, y, steps, rate, batch, seed, u, v, z):
    b = u[:]
    t = 0
    for step in range(steps):
        if step == 0:
            b = u[:]
        else:
            t = t + step
    u[0] = 7
    return b[0], t, u.sum()


def input_part(x, y, steps, rate, batch, seed, u, v, z):
    b = u[1:]
    t = 0
    for step in range(steps):
        if step == 0:
            b = u[1:]
        else:
            t = t + step
    u[1] = 7
    return b[0], t, u.sum()


def input_write_through_b(x, y, steps, rate, batch, seed, u, v, z):
    b = u
    t = 0
    for step in range(steps):
        if step == 0:
            b = u
        else:
            t = t + step
    b[0] = 7
    return u[0], t, u.sum()


def input_unset_before(x, y, steps, rate, batch, seed, u, v, z):
    b = np.zeros(3)
    t = 0
    for step in range(steps):
        if step == 0:
            b = u
        else:
            t = t + step
    u[0] = 7
    return b[0], t, u.sum()


def input_two_inputs(x, y, steps, rate, batch, seed, u, v, z):
    b = u
    t = 0
    for step in range(steps):
        if step == 0:
            b = v
        else:
            t = t + step
    v[0] = 7
    return b[0], t, u.sum()


def input_in_list(x, y, steps, rate, batch, seed, u, v, z):
    b = [u]
    t = 0
    for step in range(steps):
        if step == 0:
            b = [u, u]
        else:
            t = t + step
    u[0] = 7
    return b[0][0], t, u.sum()


def input_in_dict(x, y, steps, rate, batch, seed, u, v, z):
    b = {'k': u}
    t = 0
    for step in range(steps):
        if step == 0:
            b = {'k': u}
        else:
            t = t + step
    u[0] = 7
    return b['k'][0], t, u.sum()


def local_array(x, y, steps, rate, batch, seed, u, v, z):
    a = np.zeros(3); b = np.ones(3)
    t = 0
    for step in range(steps):
        if step == 0:
            b = a
        else:
            t = t + step
    a[0] = 7
    return b[0], t, u.sum()


def local_view(x, y, steps, rate, batch, seed, u, v, z):
    a = np.zeros(3); b = np.ones(3)
    t = 0
    for step in range(steps):
        if step == 0:
            b = a[:]
        else:
            t = t + step
    a[0] = 7
    return b[0], t, u.sum()


def identity(x, y, steps, rate, batch, seed, u, v, z):
    b = u
    t = 0
    for step in range(steps):
        if step == 0:
            b = u
        else:
            t = t + step
    pass
    return b is u, t, u.sum()


def input_transposed(x, y, steps, rate, batch, seed, u, v, z):
    m = u.reshape(1, 3); b = m
    t = 0
    for step in range(steps):
        if step == 0:
            b = m.T
        else:
            t = t + step
    u[0] = 7
    return b.sum(), t, u.sum()


def list_input(x, y, steps, rate, batch, seed, u, v, z):
    q = z; b = q
    t = 0
    for step in range(steps):
        if step == 0:
            b = z
        else:
            t = t + step
    z.append(7)
    return len(b), t, u.sum()


def list_item(x, y, steps, rate, batch, seed, u, v, z):
    b = z
    t = 0
    for step in range(steps):
        if step == 0:
            b = z[0]
        else:
            t = t + step
    z[0].append(7)
    return len(b), t, u.sum()


def input_changed_in_loop(x, y, steps, rate, batch, seed, u, v, z):
    b = np.zeros(3)
    t = 0
    for step in range(steps):
        if step == 0:
            b = u
        else:
            t = t + step
            u[1] += step
    u[0] += 7
    return b[0], t, u.sum()


def last_iteration(x, y, steps, rate, batch, seed, u, v, z):
    b = np.zeros(3)
    for step in range(steps):
        if step < steps - 1:
            pass
        else:
            b = u
    u[0] = 7
    return b[0]


def early_stopping(x, y, steps, rate, batch, seed, u, v, z):
    w, best, low = np.zeros(3), u, 9.0
    for step in range(steps):
        w = w - 0.1 * (w - step % 3)
        if abs(w.sum() - 0.3) < low:
            low = abs(w.sum() - 0.3)
            best = w
        else:
            low = low * 1.01
    w[0] = 7
    return best, low, best is w


def gaps_view(x, y, steps, rate, batch, seed, u, v, z):
    b = u[:]
    t = 0
    for step in range(steps):
        if step == 0:
            b = u[:]
        else:
            t = t + step
    u[-1] = 7
    return b.copy(), t, u.sum()


def gaps_reversed(x, y, steps, rate, batch, seed, u, v, z):
    b = u[::-1]
    t = 0
    for step in range(steps):
        if step == 0:
            b = u[::-1]
        else:
            t = t + step
    u[-1] = 7
    return b.copy(), t, u.sum()


def gaps_columns(x, y, steps, rate, batch, seed, u, v, z):
    b = u[1:, ::2]
    t = 0
    for step in range(steps):
        if step == 0:
            b = u[1:, ::2]
        else:
            t = t + step
    u[-1] = 7
    return b.copy(), t, u.sum()


def given(x, y, seed):
    return np.arange(3.0), np.ones(3), [[1], [2]]


for name in [name for name, value in [*globals().items()] if callable(value) and name != "given"]:
    globals()["make_" + name] = given


def make_gaps_view(x, y, seed):
    return np.arange(12.0)[::2], None, None


make_gaps_reversed = make_gaps_view


def make_gaps_columns(x, y, seed):
    return np.arange(48.0).reshape(6, 8)[::2, 1:6], None, None
