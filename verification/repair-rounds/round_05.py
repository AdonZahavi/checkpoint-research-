import abc
import bisect
import collections
import dataclasses
import enum
import functools
import heapq
import io
import itertools
import math
import random
import typing
import numpy as np
import numpy.ma
import scipy.integrate
import scipy.optimize
import scipy.sparse
import scipy.spatial
import scipy.stats
from scipy.special import expit


def gradient(x, y, w, rows=slice(None)):
    return x[rows].T @ (expit(x[rows] @ w) - y[rows]) / len(y[rows])


class Base(abc.ABC):
    @abc.abstractmethod
    def sample(self, n): ...

    def batches(self, n, k):
        return [self.sample(n) for _ in range(k)]


class Walk(Base):
    def __init__(self, count):
        self.count, self.at = count, 0

    def sample(self, n):
        self.at += n
        return (np.arange(n) + self.at) % self.count


def inherited_method(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    source = Walk(len(y))
    for step in range(steps):
        for rows in source.batches(batch, 2):
            w = w - rate * gradient(x, y, w, rows)
    return w


def make_inherited_argument(x, y, seed):
    return (Walk(len(y)),)


def inherited_argument(x, y, steps, rate, batch, seed, source):
    w = np.zeros(x.shape[1])
    for step in range(steps):
        for rows in source.batches(batch, 2):
            w = w - rate * gradient(x, y, w, rows)
    return w


class Slots:
    __slots__ = ("w", "t")

    def __init__(self, n):
        self.w, self.t = np.zeros(n), 0


def slots_object(x, y, steps, rate, batch, seed):
    state = Slots(x.shape[1])
    for step in range(steps):
        state.t += 1
        state.w = state.w - rate / state.t * gradient(x, y, state.w)
    return state.w, state.t


class Point(typing.NamedTuple):
    w: np.ndarray
    v: np.ndarray


def named_tuple(x, y, steps, rate, batch, seed):
    state = Point(np.zeros(x.shape[1]), np.zeros(x.shape[1]))
    for step in range(steps):
        state.v[:] = 0.9 * state.v + gradient(x, y, state.w)
        np.subtract(state.w, rate * state.v, out=state.w)
    return state


class Phase(enum.Enum):
    WARM = 1
    MAIN = 2


def enum_state(x, y, steps, rate, batch, seed):
    w, phase = np.zeros(x.shape[1]), Phase.WARM
    for step in range(steps):
        w = w - (0.1 if phase is Phase.WARM else rate) * gradient(x, y, w)
        if abs(w).sum() > 0.3:
            phase = Phase.MAIN
    return w, phase.name


def none_sentinel(x, y, steps, rate, batch, seed):
    w, velocity = np.zeros(x.shape[1]), None
    for step in range(steps):
        g = gradient(x, y, w)
        velocity = g if velocity is None else 0.9 * velocity + g
        w = w - rate * velocity
    return w


class Cached:
    def __init__(self, x):
        self.x, self.made = x, 0

    @functools.cached_property
    def gram(self):
        self.made += 1
        return self.x.T @ self.x


def cached_property(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    cached = Cached(x)
    for step in range(steps):
        w = w - rate * (cached.gram @ w - x.T @ y) / 100
    return w, cached.made


def make_cached_argument(x, y, seed):
    return (Cached(x),)


def cached_argument(x, y, steps, rate, batch, seed, cached):
    w = np.zeros(x.shape[1])
    for step in range(steps):
        w = w - rate * (cached.gram @ w - x.T @ y) / 100
    return w, cached.made


def sparse_in_place(x, y, steps, rate, batch, seed):
    a = scipy.sparse.csr_matrix(np.where(abs(x) > 1, x, 0))
    w = np.zeros(x.shape[1])
    for step in range(steps):
        w = w - rate * a.T @ (expit(a @ w) - y) / len(y)
        a.data *= 0.95
        a[0, step] = 1.0
    return w, a.toarray()


def sparse_lil(x, y, steps, rate, batch, seed):
    a = scipy.sparse.lil_matrix((12, 12))
    for step in range(steps):
        a[step, (step * 5) % 12] = a.sum() + 1
    return a.toarray()


def masked_array(x, y, steps, rate, batch, seed):
    w = np.ma.masked_array(np.zeros(x.shape[1]), mask=False)
    for step in range(steps):
        w -= rate * gradient(x, y, w.filled(0))
        w[step % 12] = np.ma.masked if step % 3 == 0 else 0.5
    return w.filled(-1), w.mask


def heap_replace(x, y, steps, rate, batch, seed):
    best = [(-math.inf, k) for k in range(3)]
    w = np.zeros(x.shape[1])
    for step in range(steps):
        w = w - rate * gradient(x, y, w)
        heapq.heappushpop(best, (float((-1) ** step * abs(w).sum()), step))
    return sorted(best)


def insort(x, y, steps, rate, batch, seed):
    seen = []
    for step in range(steps):
        bisect.insort(seen, float(np.random.normal()) + len(seen))
    return seen


def string_buffer(x, y, steps, rate, batch, seed):
    out = io.StringIO()
    w = np.zeros(x.shape[1])
    for step in range(steps):
        w = w - rate * gradient(x, y, w)
        print(f"{step} {w.sum():.4f}", file=out)
    return w, out.getvalue()


def quad_callback(x, y, steps, rate, batch, seed):
    calls, total = [], 0.0
    for step in range(steps):
        total += scipy.integrate.quad(lambda t: calls.append(t) or t + total, 0, 1)[0]
    return total, len(calls)


def ode_step(x, y, steps, rate, batch, seed):
    solver = scipy.integrate.RK45(lambda t, z: -z + math.sin(t), 0, np.ones(3), 50)
    out = []
    for step in range(steps):
        solver.step()
        out.append(solver.y.copy())
    return out


def root_warm(x, y, steps, rate, batch, seed):
    z = np.ones(3)
    for step in range(steps):
        z = scipy.optimize.root(lambda v: v ** 3 - z - step, z).x
    return z


def evolution_scipy(x, y, steps, rate, batch, seed):
    out = []
    for step in range(3 if steps else 0):
        found = scipy.optimize.differential_evolution(lambda v: (v ** 2).sum(), [(-1, 1)] * 2, maxiter=2, popsize=4)
        out.append(found.x)
    return out


def bootstrap_rng(x, y, steps, rate, batch, seed):
    own = np.random.default_rng(seed)
    out = []
    for step in range(steps):
        found = scipy.stats.bootstrap((x[:, step],), np.mean, n_resamples=20, rng=own)
        out.append(found.standard_error)
    return out


def tree_queries(x, y, steps, rate, batch, seed):
    points = x[:, :2].copy()
    for step in range(steps):
        near = scipy.spatial.cKDTree(points).query(points, k=3)[1]
        points = points[near].mean(1) + 0.01 * np.random.normal(size=points.shape)
    return points


def nditer_write(x, y, steps, rate, batch, seed):
    w = np.zeros(4)
    for step in range(steps):
        with np.nditer(w, op_flags=["readwrite"]) as cells:
            for cell in cells:
                cell[...] = 0.5 * cell + step
    return w


def rows_of_matrix(x, y, steps, rate, batch, seed):
    table = np.zeros((4, 3))
    for step in range(steps):
        for k, row in enumerate(table):
            row += k + table.sum() * 0.01
    return table


def unpacked_rows(x, y, steps, rate, batch, seed):
    table = np.zeros((3, 4))
    a, b, c = table
    for step in range(steps):
        a += b.sum() + 1
        b -= 0.5 * c + step
        c[step % 4] = a.mean()
    return table


def fancy_ix(x, y, steps, rate, batch, seed):
    table = np.zeros((5, 5))
    for step in range(steps):
        table[np.ix_([step % 5, (step + 1) % 5], [0, 2])] += table.trace() + 1
        np.fill_diagonal(table, table.diagonal() * 0.5 + 1)
    return table


def object_array(x, y, steps, rate, batch, seed):
    cells = np.empty(3, dtype=object)
    cells[:] = [np.zeros(2), [], {}]
    for step in range(steps):
        cells[0] += step
        cells[1].append(float(cells[0].sum()))
        cells[2][step] = len(cells[1])
    return cells[0], cells[1], cells[2]


def chained_assign(x, y, steps, rate, batch, seed):
    a = b = np.zeros(3)
    for step in range(steps):
        a = a + 1
        b += a
    return a, b


def swap_buffers(x, y, steps, rate, batch, seed):
    now, before = np.zeros(4), np.ones(4)
    for step in range(steps):
        np.add(now * 0.5, before, out=before)
        now, before = before, now
    return now, before


def delete_and_rebuild(x, y, steps, rate, batch, seed):
    state = {"a": np.zeros(2)}
    for step in range(steps):
        old = state.pop("a")
        state["b"] = old + step
        state["a"] = state["b"] * 0.5
        del state["b"]
    return state


def global_seed_reset(x, y, steps, rate, batch, seed):
    out = []
    for step in range(steps):
        if step % 5 == 0:
            np.random.seed(step)
        out.append(np.random.random())
    return out


def get_set_state(x, y, steps, rate, batch, seed):
    out = []
    keep = np.random.get_state()
    for step in range(steps):
        out.append(np.random.random())
        if step % 4 == 3:
            np.random.set_state(keep)
    return out


def chain_map(x, y, steps, rate, batch, seed):
    base, top = {"rate": rate}, {}
    settings = collections.ChainMap(top, base)
    w = np.zeros(x.shape[1])
    for step in range(steps):
        settings["rate"] = settings["rate"] * 0.9
        w = w - settings["rate"] * gradient(x, y, w)
    return w, top


def tee_streams(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    first, second = itertools.tee(iter(range(100)))
    next(second)
    for step in range(steps):
        w = w - rate * gradient(x, y, w, [next(first) % 48, next(second) % 48])
    return w


def groupby_accumulate(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    totals = itertools.accumulate(range(1, 100))
    for step in range(steps):
        w = w - rate / next(totals) * gradient(x, y, w)
    return w


def starmap_stream(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    stream = itertools.starmap(pow, zip(itertools.repeat(0.9), itertools.count()))
    for step in range(steps):
        w = w - rate * next(stream) * gradient(x, y, w)
    return w


@functools.lru_cache(maxsize=None)
def table_of(n):
    return np.arange(n, dtype=float)


def cached_function(x, y, steps, rate, batch, seed):
    total = np.zeros(4)
    for step in range(steps):
        part = table_of(4)
        total = total + part * step
    return total


def early_return(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    for step in range(steps):
        w = w - rate * gradient(x, y, w)
        if abs(w).sum() > 0.9:
            return w, step
    return w, -1


def for_else(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    for step in range(steps):
        w = w - rate * gradient(x, y, w)
        if abs(w).sum() > 100:
            break
    else:
        w = w * 2
    return w


def try_finally(x, y, steps, rate, batch, seed):
    w, fails = np.zeros(x.shape[1]), []
    for step in range(steps):
        try:
            if step % 4 == 2:
                raise ValueError(step)
            w = w - rate * gradient(x, y, w)
        except ValueError as error:
            fails.append(str(error))
        finally:
            w = w * 0.99
    return w, fails


def reversed_loop(x, y, steps, rate, batch, seed):
    beta = np.zeros((13, 3))
    for step in reversed(range(steps)):
        beta[step] = 0.5 * beta[step + 1] + step
    return beta


def zip_loop(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    rates = [rate * 0.9 ** k for k in range(steps)]
    for step, now in zip(range(steps), rates):
        w = w - now * gradient(x, y, w)
        rates.append(now)
        if step == 11:
            break
    return w, len(rates)


def list_growing_loop(x, y, steps, rate, batch, seed):
    todo = [1]
    total = 0
    for step in todo:
        total = total * 0.5 + step
        if len(todo) < steps:
            todo.append(step * 2 % 7 + 1)
    return total, todo


def dataclass_defaults(x, y, steps, rate, batch, seed):
    @dataclasses.dataclass
    class Log:
        values: list = dataclasses.field(default_factory=list)
    log = Log()
    for step in range(steps):
        log.values.append(step * len(log.values))
    return log.values


def lambda_loader(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    pick = lambda: random.sample(range(len(y)), batch)
    for step in range(steps):
        w = w - rate * gradient(x, y, w, pick())
    return w


def inner_numpy_random(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])

    def pick():
        return np.random.randint(0, len(y), batch)

    for step in range(steps):
        w = w - rate * gradient(x, y, w, pick())
    return w


def pick_python():
    return [random.randrange(48) for _ in range(8)]


def helper_python_random(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    for step in range(steps):
        w = w - rate * gradient(x, y, w, pick_python())
    return w


class Picker:
    def __init__(self, count):
        self.count = count

    def pick(self, n):
        return random.sample(range(self.count), n)


def make_method_python_random(x, y, seed):
    return (Picker(len(y)),)


def method_python_random(x, y, steps, rate, batch, seed, picker):
    w = np.zeros(x.shape[1])
    for step in range(steps):
        w = w - rate * gradient(x, y, w, picker.pick(batch))
    return w


def method_python_random_local(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    picker = Picker(len(y))
    for step in range(steps):
        w = w - rate * gradient(x, y, w, picker.pick(batch))
    return w


def make_function_argument(x, y, seed):
    return (pick_python,)


def function_argument(x, y, steps, rate, batch, seed, pick):
    w = np.zeros(x.shape[1])
    for step in range(steps):
        w = w - rate * gradient(x, y, w, pick())
    return w


def enumerate_growing(x, y, steps, rate, batch, seed):
    todo, total = [1], 0
    for step in enumerate(todo):
        total = total * 0.5 + step[1] + step[0]
        if len(todo) < steps:
            todo.append(step[1] * 2 % 7 + 1)
    return total, todo
