"""Round 8: ordinary code, with the parts that broke earlier rounds in new combinations."""
import abc
import array
import bisect
import collections
import copy
import enum
import functools
import heapq
import itertools
import math
import random
import string
import typing
import weakref
import numpy as np
import pandas as pd
import scipy.integrate
import scipy.sparse
import scipy.sparse.linalg
import scipy.stats
from scipy.special import expit
from sklearn.base import BaseEstimator, clone
from sklearn.linear_model import Ridge, SGDRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def grad(x, y, w):
    return x.T @ (expit(x @ w) - y) / len(y)


class Dataset:
    def __init__(self, x, y):
        self.x, self.y, self.reads = x, y, 0

    def __len__(self):
        return len(self.y)

    def __getitem__(self, k):
        self.reads += 1
        noise = np.random.normal(size=self.x.shape[1]) * 0.1
        return self.x[k] + noise, self.y[k]


class Loader:
    def __init__(self, dataset, batch, order):
        self.dataset, self.batch, self.order = dataset, batch, order

    def __iter__(self):
        rows = list(self.order)
        for k in range(0, len(rows), self.batch):
            items = [self.dataset[i] for i in rows[k:k + self.batch]]
            yield np.array([a for a, _ in items]), np.array([b for _, b in items])


class RandomOrder:
    def __init__(self, n):
        self.n, self.epoch = n, 0

    def __iter__(self):
        self.epoch += 1
        rows = list(range(self.n))
        random.shuffle(rows)
        return iter(rows)


def torch_style(x, y, steps, rate, batch, seed):
    data = Dataset(x, y)
    loader, w = Loader(data, batch, RandomOrder(len(data))), np.zeros(x.shape[1])
    for epoch in range(steps):
        for a, b in loader:
            w = w - rate * grad(a, b, w)
    return w, data.reads


def loaders_in_dict(x, y, steps, rate, batch, seed):
    sets = {"train": Loader(Dataset(x[:40], y[:40]), batch, RandomOrder(40)), "test": Loader(Dataset(x[40:], y[40:]), 8, range(8))}
    w, losses = np.zeros(x.shape[1]), []
    for epoch in range(steps):
        for phase in ("train", "test"):
            for a, b in sets[phase]:
                if phase == "train":
                    w -= rate * grad(a, b, w)
                else:
                    losses.append(np.logaddexp(0, -(2 * b - 1) * (a @ w)).mean())
    return w, losses


def loaders_in_list(x, y, steps, rate, batch, seed):
    loaders = [Loader(Dataset(x[k::2], y[k::2]), batch, RandomOrder(24)) for k in range(2)]
    w = np.zeros(x.shape[1])
    for epoch in range(steps):
        a, b = next(iter(loaders[epoch % 2]))
        w = w - rate * grad(a, b, w)
    return w


def loader_in_tuple(x, y, steps, rate, batch, seed):
    pair = Loader(Dataset(x, y), batch, RandomOrder(48)), 0.5
    w = np.zeros(x.shape[1])
    for epoch in range(steps):
        for a, b in pair[0]:
            w = w - rate * pair[1] * grad(a, b, w)
    return w


def zip_loaders(x, y, steps, rate, batch, seed):
    one, two = [Loader(Dataset(x[k::2], y[k::2]), batch, RandomOrder(24)) for k in range(2)]
    w = np.zeros(x.shape[1])
    for epoch in range(steps):
        for (a, b), (c, d) in zip(one, two):
            w = w - rate * (grad(a, b, w) + grad(c, d, w))
    return w


def infinite_loader(x, y, steps, rate, batch, seed):
    loader = Loader(Dataset(x, y), batch, RandomOrder(48))
    it, w = iter(loader), np.zeros(x.shape[1])
    for step in range(steps):
        try:
            a, b = next(it)
        except StopIteration:
            it = iter(loader)
            a, b = next(it)
        w = w - rate * grad(a, b, w)
    return w


class Metric:
    def __init__(self):
        self.total, self.n = 0.0, 0

    def update(self, value, n=1):
        self.total += value * n
        self.n += n

    @property
    def average(self):
        return self.total / max(self.n, 1)

    def reset(self):
        self.__init__()


def metrics(x, y, steps, rate, batch, seed):
    meters, w, log = {k: Metric() for k in ("loss", "accuracy")}, np.zeros(x.shape[1]), []
    for epoch in range(steps):
        p = expit(x @ w)
        meters["loss"].update(-np.log(np.where(y == 1, p, 1 - p)).mean(), len(y))
        meters["accuracy"].update(((p > .5) == y).mean())
        if epoch % 4 == 3:
            log.append({k: m.average for k, m in meters.items()})
            meters["accuracy"].reset()
        w -= rate * grad(x, y, w)
    return w, log, meters["loss"].average


class Mode(enum.Enum):
    WARM = 1
    MAIN = 2


def state_machine(x, y, steps, rate, batch, seed):
    mode, w, count = Mode.WARM, np.zeros(x.shape[1]), collections.Counter()
    for step in range(steps):
        match mode:
            case Mode.WARM:
                w = w - 0.1 * rate * grad(x, y, w)
                if step > 3:
                    mode = Mode.MAIN
            case _:
                w = w - rate * grad(x, y, w)
        count[mode.name] += 1
    return w, count


def if_state_machine(x, y, steps, rate, batch, seed):
    mode, w, count = Mode.WARM, np.zeros(x.shape[1]), collections.Counter()
    for step in range(steps):
        if mode is Mode.WARM:
            w = w - 0.1 * rate * grad(x, y, w)
            if step > 3:
                mode = Mode.MAIN
        else:
            w = w - rate * grad(x, y, w)
        count[mode.name] += 1
    return w, count


def data_frame_log(x, y, steps, rate, batch, seed):
    log, w = pd.DataFrame(columns=["step", "norm"]), np.zeros(x.shape[1])
    for step in range(steps):
        w = w - rate * grad(x, y, w)
        log.loc[len(log)] = [step, float(np.linalg.norm(w))]
    return log.to_numpy().astype(float), w


def data_frame_column(x, y, steps, rate, batch, seed):
    frame = pd.DataFrame(x[:, :3], columns=list("abc"))
    for step in range(steps):
        frame["d"] = frame["a"] * 0.5 + frame.get("d", 0)
        frame.loc[step, "a"] += frame["d"].sum()
        frame = frame.sample(frac=1, random_state=step)
    return frame.to_numpy()


def data_frame_groups(x, y, steps, rate, batch, seed):
    frame, means = pd.DataFrame({"g": y, "v": x[:, 0]}), []
    for step in range(steps):
        means.append(frame.groupby("g")["v"].mean().tolist())
        frame["v"] *= 0.9
        frame["v"] += np.random.normal(size=len(frame))
    return means


def heap(x, y, steps, rate, batch, seed):
    queue, done = [(float(abs(v)), k) for k, v in enumerate(x[0])], []
    heapq.heapify(queue)
    for step in range(steps):
        cost, k = heapq.heappop(queue)
        done.append(k)
        heapq.heappush(queue, (cost + random.random(), k + 100))
        heapq.heappushpop(queue, (cost * 2, step))
    return done, queue


def bisect_list(x, y, steps, rate, batch, seed):
    seen = []
    for step in range(steps):
        bisect.insort(seen, random.random())
        seen[0] *= 0.5
    return seen


def python_array(x, y, steps, rate, batch, seed):
    a = array.array("d", [0.0] * 5)
    for step in range(steps):
        a[step % 5] += random.random() + sum(a)
    return list(a)


def bytearray_state(x, y, steps, rate, batch, seed):
    a = bytearray(5)
    for step in range(steps):
        a[step % 5] = (a[step % 5 - 1] + step) % 256
    return bytes(a)


class Model(BaseEstimator):
    def __init__(self, rate=0.1, seed=None):
        self.rate, self.seed = rate, seed

    def partial_fit(self, x, y):
        if not hasattr(self, "coef_"):
            self.coef_ = np.zeros(x.shape[1])
            self.rng_ = np.random.default_rng(self.seed)
        rows = self.rng_.integers(0, len(y), 8)
        self.coef_ -= self.rate * grad(x[rows], y[rows], self.coef_)
        return self

    def predict(self, x):
        return expit(x @ self.coef_)


def own_estimator(x, y, steps, rate, batch, seed):
    model, scores = Model(rate, seed), []
    for step in range(steps):
        model.partial_fit(x, y)
        scores.append(((model.predict(x) > .5) == y).mean())
    return model.coef_, scores


def clone_and_keep(x, y, steps, rate, batch, seed):
    model, kept = Model(rate, seed).partial_fit(x, y), []
    for step in range(steps):
        kept.append(clone(model).partial_fit(x, y).coef_ + model.coef_)
        model.partial_fit(x, y)
        if step == 5:
            best = copy.deepcopy(model)
    return kept, best.coef_


def pipeline_models(x, y, steps, rate, batch, seed):
    residual, models = y.copy(), []
    for step in range(steps):
        model = make_pipeline(StandardScaler(), Ridge(1.0 + step))
        columns = np.random.choice(x.shape[1], 3, replace=False)
        model.fit(x[:, columns], residual)
        residual -= rate * model.predict(x[:, columns])
        models.append((columns, model))
    return residual, [m[-1].coef_ for _, m in models]


def out_of_core(x, y, steps, rate, batch, seed):
    chunks = itertools.cycle(zip(np.array_split(x, 5), np.array_split(y, 5)))
    model = SGDRegressor(random_state=seed)
    for step in range(steps):
        a, b = next(chunks)
        model.partial_fit(a, b)
    return model.coef_, model.t_


def make_visits(x, y, seed):
    return ({"n": 0, "path": []},)


def visits(x, y, steps, rate, batch, seed, info):
    w = np.zeros(x.shape[1])
    for step in range(steps):
        info["n"] += 1
        w = w - rate / info["n"] * grad(x, y, w)
        info["path"].append(w)
    return w, info


def record(info, **values):
    for k, v in values.items():
        info.setdefault(k, []).append(v)


def keyword_log(x, y, steps, rate, batch, seed):
    info, w = {}, np.zeros(x.shape[1])
    for step in range(steps):
        w = w - rate * grad(x, y, w)
        record(info, step=step, norm=w @ w)
    return info


def apply_all(functions, *arguments):
    for f in functions:
        arguments = f(*arguments),
    return arguments[0]


def function_list(x, y, steps, rate, batch, seed):
    rng = np.random.default_rng(seed)
    chain = [np.tanh, lambda a: a + rng.normal(size=a.shape), functools.partial(np.clip, a_min=-1, a_max=1)]
    w = np.zeros(x.shape[1])
    for step in range(steps):
        w = w - rate * grad(apply_all(chain, x), y, w)
    return w


def running_statistics(x, y, steps, rate, batch, seed):
    n, mean, m2 = 0, np.zeros(x.shape[1]), np.zeros(x.shape[1])
    for row in x:
        n += 1
        d = row - mean
        mean += d / n
        m2 += d * (row - mean)
    return n, mean, m2


def over_dict(x, y, steps, rate, batch, seed):
    grid, out = {f"r{k}": 0.1 * k for k in range(8)}, {}
    for name, r in grid.items():
        w = np.zeros(x.shape[1])
        for _ in range(3):
            w -= r * grad(x, y, w) + 0.01 * np.random.normal(size=len(w))
        out[name] = w
    return out


def over_enumerate_zip(x, y, steps, rate, batch, seed):
    w, seen = np.zeros(x.shape[1]), []
    for k, (row, label) in enumerate(zip(x, y)):
        w += rate * (label - expit(row @ w)) * row
        if k % 10 == 0:
            seen.append(w.copy())
    return w, seen


def over_product(x, y, steps, rate, batch, seed):
    best, log = (np.inf, None), []
    for a, b in itertools.product([0.1, 1.0, 10.0], [1, 2, 3]):
        model = Ridge(a).fit(x[:, :b], y)
        loss = ((model.predict(x[:, :b]) - y) ** 2).mean() + 0.1 * random.random()
        log.append(loss)
        if loss < best[0]:
            best = loss, (a, b, model.coef_)
    return best, log


def ode_steps(x, y, steps, rate, batch, seed):
    state, t = np.array([1.0, 0.0]), 0.0
    f = lambda t, s: np.array([s[1], -math.sin(s[0])])
    for step in range(steps):
        state = scipy.integrate.solve_ivp(f, (t, t + 0.3), state).y[:, -1]
        t += 0.3
    return state, t


def ode_object(x, y, steps, rate, batch, seed):
    solver, path = scipy.integrate.RK45(lambda t, s: np.array([s[1], -s[0]]), 0, np.array([1.0, 0]), 100), []
    for step in range(steps):
        solver.step()
        path.append(solver.y)
    return path, solver.t


def sparse_updates(x, y, steps, rate, batch, seed):
    a = scipy.sparse.lil_matrix((10, 10))
    for step in range(steps):
        i, j = np.random.randint(0, 10, 2)
        a[i, j] += step + 1
        if step % 4 == 3:
            a = (a.tocsr() @ a.tocsr()).tolil()
            a[0, 0] += 1
    return a.toarray()


def sparse_in_place(x, y, steps, rate, batch, seed):
    a = scipy.sparse.random(10, 10, 0.3, random_state=seed, format="csr")
    data = a.data
    for step in range(steps):
        data *= 0.9
        data += a.sum() / 100
        a.data[step] = 0
    return a.toarray()


def grid_view(x, y, steps, rate, batch, seed):
    u = np.zeros((8, 8))
    inner, edge = u[1:-1, 1:-1], u[0]
    edge[:] = 1
    for step in range(steps):
        inner[:] = 0.25 * (u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:])
        edge *= 1.1
    return u


def swap_buffers(x, y, steps, rate, batch, seed):
    now, new = np.random.rand(20), np.empty(20)
    first = now
    for step in range(steps):
        new[1:-1] = (now[:-2] + now[2:]) / 2
        new[[0, -1]] = now[[-1, 0]]
        now, new = new, now
    return now, new, first is now


def linked_nodes(x, y, steps, rate, batch, seed):
    class_ = collections.namedtuple("Node", "value next")
    head = None
    for step in range(steps):
        head = (step * random.random(), head)
    out = []
    while head:
        out.append(head[0])
        head = head[1]
    return out


class Node:
    def __init__(self, value):
        self.value, self.children, self.parent, self.n = value, [], None, 0

    def add(self, value):
        node = Node(value)
        node.parent = self
        self.children.append(node)
        return node


def tree_search(x, y, steps, rate, batch, seed):
    root = Node(0.0)
    for step in range(steps * 2):
        node = root
        while node.children and random.random() < 0.7:
            node = max(node.children, key=lambda c: c.value / (c.n + 1) + random.random())
        leaf = node.add(random.random())
        value = leaf.value
        while leaf:
            leaf.n += 1
            leaf.value += value
            leaf = leaf.parent
    out, todo = [], [root]
    while todo:
        node = todo.pop()
        out.append((node.value, node.n, len(node.children)))
        todo += node.children
    return out


def characters(x, y, steps, rate, batch, seed):
    text = "".join(random.choices("abc", k=60))
    counts = collections.defaultdict(collections.Counter)
    line = "a"
    for step in range(steps):
        part = text[step * 5:step * 5 + 6]
        for a, b in zip(part, part[1:]):
            counts[a][b] += 1
        options = counts[line[-1]]
        line += random.choices(list(options), options.values())[0] if options else "a"
    return line, {k: dict(v) for k, v in counts.items()}


def named_tuple_state(x, y, steps, rate, batch, seed):
    State = Adam
    state = State(np.zeros(x.shape[1]), np.zeros(x.shape[1]), np.zeros(x.shape[1]), 0)
    for step in range(steps):
        state = adam(state, grad(x, y, state.w), rate)
    return tuple(state)


class Adam(typing.NamedTuple):
    w: np.ndarray
    m: np.ndarray
    v: np.ndarray
    t: int


def adam(s, g, rate):
    m, v, t = 0.9 * s.m + 0.1 * g, 0.99 * s.v + 0.01 * g * g, s.t + 1
    return Adam(s.w - rate * m / (1 - 0.9 ** t) / (np.sqrt(v / (1 - 0.99 ** t)) + 1e-8), m, v, t)


class Base(abc.ABC):
    def __init__(self):
        self.log = []

    def step(self, w, g):
        self.log.append(float(g @ g))
        return self.move(w, g)

    @abc.abstractmethod
    def move(self, w, g):
        ...


class Nesterov(Base):
    def __init__(self, rate):
        super().__init__()
        self.rate, self.v = rate, 0

    def move(self, w, g):
        before = self.v
        self.v = 0.9 * self.v - self.rate * g
        return w - 0.9 * before + 1.9 * self.v


def abstract_optimizer(x, y, steps, rate, batch, seed):
    optimizer, w = Nesterov(rate / 5), np.zeros(x.shape[1])
    for step in range(steps):
        w = optimizer.step(w, grad(x, y, w))
    return w, optimizer.log


def nested_loops_break(x, y, steps, rate, batch, seed):
    w, tries = np.zeros(x.shape[1]), 0
    for step in range(steps):
        g = grad(x, y, w)
        for t in (4, 2, 1, .5):
            tries += 1
            new = w - t * g
            if np.logaddexp(0, -(2 * y - 1) * (x @ new)).mean() < np.logaddexp(0, -(2 * y - 1) * (x @ w)).mean():
                break
        else:
            continue
        w = new
        if tries > 30:
            break
    return w, tries, t


def try_finally(x, y, steps, rate, batch, seed):
    w, failures, ends = np.zeros(x.shape[1]), [], 0
    for step in range(steps):
        try:
            if random.random() < 0.3:
                raise FloatingPointError(step)
            w = w - rate * grad(x, y, w)
        except FloatingPointError as error:
            failures.append(error.args[0])
        finally:
            ends += 1
    return w, failures, ends


def walrus(x, y, steps, rate, batch, seed):
    w, last = np.zeros(x.shape[1]), np.inf
    for step in range(steps):
        if (norm := float(np.linalg.norm(g := grad(x, y, w)))) < 1e-3 or abs(last - norm) < 1e-9:
            break
        w, last = w - rate * g, norm
    return w, last, norm


import helpers
import sampler


def helper_given_sampler(x, y, steps, rate, batch, seed):
    s, out = sampler.Sampler(), []
    for step in range(steps):
        out.append(helpers.advance(s))
    return out


def make_sampler_argument(x, y, seed):
    return {"s": [sampler.Sampler()]}, helpers


def sampler_argument(x, y, steps, rate, batch, seed, box, helpers):
    out = []
    for step in range(steps):
        out.append(helpers.advance(box["s"][0]))
    return out


def sampler_in_dict(x, y, steps, rate, batch, seed):
    box, out = {"s": sampler.Sampler()}, []
    for step in range(steps):
        out.append(box["s"].pick(100))
    return out


def sampler_with(x, y, steps, rate, batch, seed):
    box, out = [sampler.Sampler()], []
    for step in range(steps):
        with box[0] as s:
            out.append(s.v)
    return out


def sampler_visit(x, y, steps, rate, batch, seed):
    box, out = [sampler.Sampler(), sampler.Sampler()], []
    for step in range(steps):
        out.append(helpers.visit(box, lambda s: s.pick(50)))
    return out


def sampler_loop(x, y, steps, rate, batch, seed):
    box, out = [sampler.Sampler(), sampler.Sampler()], []
    for step in range(steps):
        for s in box:
            out.append(s.pick(50))
    return out


def sampler_wrapped(x, y, steps, rate, batch, seed):
    loader, out = Loader([sampler.Sampler()], 1, [0]), []
    for step in range(steps):
        out.append(loader.dataset[0].step())
    return out
