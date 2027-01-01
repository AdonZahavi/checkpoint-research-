"""Round 14: masked arrays, matrices and other classes of arrays, alone and with parts that share their memory."""
import numpy as np


class Named(np.ndarray):
    pass


def masked_part(x, y, steps, rate, batch, seed, m):
    s = 0.0
    part = m[0:2]
    for step in range(steps):
        part[:] = step
        s = s * 0.5 + m.sum()
        part = m[step % 3:step % 3 + 2]
    return s, m.data, m.mask


def masked_nested(x, y, steps, rate, batch, seed, m):
    s = 0.0
    for r in range(2):
        part = m[0:2]
        for i in range(4):  # saved here
            part[:] = i
            s = s * 0.5 + m.sum()
            part = m[0:2]
    return s


def mask_changes(x, y, steps, rate, batch, seed, m):
    s = 0.0
    for step in range(steps):
        m[step % 6, step % 8] = np.ma.masked
        m[(step + 1) % 6] += step
        s = s * 0.5 + m.sum()
    return s, m.data, np.ma.getmaskarray(m)


def mask_starts_empty(x, y, steps, rate, batch, seed):
    m = np.ma.masked_array(np.ones((6, 8)))
    for step in range(steps):
        if step == 3:
            m[2] = np.ma.masked
        m = m * 1.5 + step
    return m.data, np.ma.getmaskarray(m), m.fill_value


def mask_of_part(x, y, steps, rate, batch, seed, m):
    part = m[1:3]
    for step in range(steps):
        part[step % 2, step % 8] = np.ma.masked
        part = m[1:3]
        m[2, 7] = step
    part[0] = 77
    return m.data, np.ma.getmaskarray(m), np.ma.getmaskarray(part)


def mask_is_kept(x, y, steps, rate, batch, seed, m):
    mask = m.mask
    for step in range(steps):
        mask = m.mask
        m[step % 6, 0] = np.ma.masked
        m[0, 1] += step
    return mask, m.data, np.ma.getmaskarray(m)


def plain_data_of_masked(x, y, steps, rate, batch, seed, m):
    data = m.data
    for step in range(steps):
        data[step % 6] += step
        data = m.data
    m[0] = 5
    return data, m.data


def masked_input_only_read(x, y, steps, rate, batch, seed, m):
    s = np.zeros(8)
    for step in range(steps):
        row = m[step % 6]
        s = s * 0.5 + row.filled(0)
    return s, row.sum()


def masked_local_shares(x, y, steps, rate, batch, seed):
    m = np.ma.masked_array(np.zeros((6, 8)), mask=np.eye(6, 8) > 0)
    top, low = m[:3], m[3:]
    for step in range(steps):
        top += low.sum() + step
        low += 1
        top, low = m[:3], m[3:]
    m[0] = 3
    return top.data, low.data, m.data


def masked_column(x, y, steps, rate, batch, seed, m):
    c = m[:, 1]
    for step in range(steps):
        c += step
        c = m[:, step % 8]
    m[:] = 2
    return c.data, np.ma.getmaskarray(c)


def masked_in_dict(x, y, steps, rate, batch, seed, m):
    d = {"all": m, "part": m[2:4]}
    for step in range(steps):
        d["part"][0] = step
        d["part"] = d["all"][step % 4:step % 4 + 2]
    m[:] += 1
    return d["part"].data, d["all"].data


def hard_mask(x, y, steps, rate, batch, seed, m):
    for step in range(steps):
        if step == 2:
            m.harden_mask()
        m[step % 6] = step
    return m.data, np.ma.getmaskarray(m)


def fill_value_changes(x, y, steps, rate, batch, seed, m):
    s = 0.0
    for step in range(steps):
        m.fill_value = step
        s = s * 0.5 + m.filled().sum()
    return s, m.fill_value


def matrix_part(x, y, steps, rate, batch, seed, a):
    part = a[0:2]
    for step in range(steps):
        part[0] = part[1] * 0.5 + step
        part = a[step % 3:step % 3 + 2]
    a[:] += 1
    return np.asarray(part), type(part).__name__, np.asarray(a)


def matrix_local(x, y, steps, rate, batch, seed):
    a = np.asmatrix(np.ones((3, 3)))
    b = a[1]
    for step in range(steps):
        a = a * 0.4 + step
        b = a[1]
    a[1] = 9
    return np.asarray(b), np.asarray(a)


def matrix_transposed(x, y, steps, rate, batch, seed, a):
    t = a.T
    for step in range(steps):
        t[0] += step
        t = a.T
    a[0] = 3
    return np.asarray(t), np.asarray(a)


def own_class(x, y, steps, rate, batch, seed):
    a = np.zeros((4, 3)).view(Named)
    row = a[1]
    for step in range(steps):
        row += step
        a = a * 0.5
        row = a[step % 4]
    a[:] = 8
    return np.asarray(row), type(row).__name__


def own_class_input(x, y, steps, rate, batch, seed, a):
    row = a[1]
    for step in range(steps):
        row += step
        row = a[step % 4]
    a[:] = 8
    return np.asarray(row), type(row).__name__


def records(x, y, steps, rate, batch, seed):
    table = np.rec.fromarrays([np.arange(4), np.ones(4)], names="n,w")
    w = table.w
    for step in range(steps):
        w += step
        table.n[step % 4] = step
        w = table.w
    table.w[:] = 3
    return w, table.n


def structured(x, y, steps, rate, batch, seed):
    table = np.zeros(4, dtype=[("n", int), ("w", float)])
    w = table["w"]
    for step in range(steps):
        w += step
        table["n"][step % 4] = step
        w = table["w"]
    table["w"][:] = 3
    return w, table["n"]


def file_in_memory(x, y, steps, rate, batch, seed, m):
    part = m[1:3]
    for step in range(steps):
        part[step % 2] += step
        part = m[1:3]
        total = m * 0.5
    m[1] = 7
    return np.asarray(part), np.asarray(m), np.asarray(total), type(part).__name__


def float32_training(x, y, steps, rate, batch, seed):
    m = np.ma.masked_invalid(np.where(x > 2, np.nan, x).astype(np.float32))
    w = np.zeros(12, np.float32)
    for step in range(steps):
        row = m[step]
        w -= np.float32(rate) * (np.ma.dot(row, w) - np.float32(y[step])) * row.filled(0)
    return w


def masked(x, y, seed):
    return (np.ma.masked_array(np.arange(48.0).reshape(6, 8), mask=np.arange(48).reshape(6, 8) % 7 == 0),)


def without_mask(x, y, seed):
    return (np.ma.masked_array(np.zeros((6, 8))),)


for name in "masked_part mask_changes mask_of_part mask_is_kept masked_input_only_read masked_column masked_in_dict hard_mask fill_value_changes".split():
    globals()["make_" + name] = masked
make_masked_nested = make_plain_data_of_masked = without_mask


def make_matrix_part(x, y, seed):
    return (np.asmatrix(np.arange(20.0).reshape(5, 4)),)


make_matrix_transposed = make_matrix_part


def make_own_class_input(x, y, seed):
    return (np.arange(12.0).reshape(4, 3).view(Named),)


def make_file_in_memory(x, y, seed):
    import tempfile
    file = tempfile.TemporaryFile()
    return (np.memmap(file, dtype=float, mode="w+", shape=(4, 3)),)
