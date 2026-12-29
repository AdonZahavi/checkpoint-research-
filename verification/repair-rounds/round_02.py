import collections
import copy
import dataclasses
import functools
import heapq
import itertools
import operator
import random
import numpy as np
import scipy.optimize
import scipy.sparse
from scipy.special import expit


def gradient(x, y, w, rows=slice(None)):
    return x[rows].T @ (expit(x[rows] @ w) - y[rows]) / len(y[rows])


class Loader:
    def __init__(self, count, size, seed):
        self.count, self.size, self.random = count, size, np.random.default_rng(seed)

    def __len__(self):
        return self.count // self.size

    def __iter__(self):
        order = self.random.permutation(self.count)
        for k in range(0, self.count, self.size):
            yield order[k:k + self.size]


def make_loader_argument(x, y, seed):
    return (Loader(len(y), 8, seed),)


def loader_argument(x, y, steps, rate, batch, seed, loader):
    w = np.zeros(x.shape[1])
    for step in range(steps):
        for rows in loader:
            w = w - rate * gradient(x, y, w, rows)
    return w


def loader_enumerate(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    loader = Loader(len(y), batch, seed)
    for step in range(steps):
        for k, rows in enumerate(loader):
            w -= rate / (k + 1) * gradient(x, y, w, rows)
    return w


def loader_next_iter(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    loader = Loader(len(y), batch, seed)
    for step in range(steps):
        rows = next(iter(loader))
        w = w - rate * gradient(x, y, w, rows)
    return w


def loader_list(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    loader = Loader(len(y), batch, seed)
    for step in range(steps):
        w = w - rate * sum(gradient(x, y, w, rows) for rows in loader)
    return w


def loader_unpack(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    loader = Loader(len(y), 24, seed)
    for step in range(steps):
        first, second = loader
        w = w - rate * gradient(x, y, w, first)
    return w


def loader_star(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    loader = Loader(len(y), 24, seed)
    for step in range(steps):
        rows = [*loader][0]
        w = w - rate * gradient(x, y, w, rows)
    return w


class Dataset:
    def __init__(self, x, y):
        self.x, self.y = x, y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, k):
        return self.x[k] + np.random.normal(size=self.x.shape[1]), self.y[k]


def make_dataset_argument(x, y, seed):
    return (Dataset(x, y),)


def dataset_argument(x, y, steps, rate, batch, seed, dataset):
    w = np.zeros(x.shape[1])
    for step in range(steps):
        a, b = dataset[step]
        w = w - rate * a * (expit(a @ w) - b)
    return w


def dataset_local(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    dataset = Dataset(x, y)
    for step in range(steps):
        a, b = dataset[step]
        w = w - rate * a * (expit(a @ w) - b)
    return w


class Schedule:
    def __init__(self, rate):
        self.now = rate

    @property
    def rate(self):
        self.now *= 0.8
        return self.now


def property_changes(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    schedule = Schedule(rate)
    for step in range(steps):
        w = w - schedule.rate * gradient(x, y, w)
    return w


def make_property_argument(x, y, seed):
    return (Schedule(0.6),)


def property_argument(x, y, steps, rate, batch, seed, schedule):
    w = np.zeros(x.shape[1])
    for step in range(steps):
        w = w - schedule.rate * gradient(x, y, w)
    return w


class Model:
    def __init__(self, n):
        self.w = np.zeros(n)
        self.calls = 0

    def __call__(self, x):
        self.calls += 1
        return expit(x @ self.w) * (1 + 0.01 * self.calls)

    def parameters(self):
        return [self.w]


def model_object(x, y, steps, rate, batch, seed):
    model = Model(x.shape[1])
    for step in range(steps):
        error = model(x) - y
        for part in model.parameters():
            part -= rate * x.T @ error / len(y)
    return model.w, model.calls


class Momentum:
    def __init__(self, parameters, rate):
        self.parameters, self.rate = parameters, rate
        self.velocity = [np.zeros_like(p) for p in parameters]

    def step(self, gradients):
        for p, v, g in zip(self.parameters, self.velocity, gradients):
            v *= 0.9
            v += g
            p -= self.rate * v


def optimizer_holds_parameters(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    optimizer = Momentum([w], rate)
    for step in range(steps):
        optimizer.step([gradient(x, y, w)])
    return w


def make_optimizer_argument(x, y, seed):
    model = Model(x.shape[1])
    return model, Momentum(model.parameters(), 0.6)


def optimizer_argument(x, y, steps, rate, batch, seed, model, optimizer):
    for step in range(steps):
        optimizer.step([gradient(x, y, model.w)])
    return model.w


def deque_rotate(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    window = collections.deque(np.arange(len(y)), maxlen=len(y))
    for step in range(steps):
        window.rotate(3)
        w = w - rate * gradient(x, y, w, list(window)[:batch])
    return w


def heap(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    queue = [(0.0, k) for k in range(len(y))]
    for step in range(steps):
        _, k = heapq.heappop(queue)
        w = w - rate * gradient(x, y, w, [k])
        heapq.heappush(queue, (float(abs(w).sum()), k))
    return w


def counter_iterator(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    numbers = itertools.count(1)
    for step in range(steps):
        w = w - rate / next(numbers) * gradient(x, y, w)
    return w


def islice_stream(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    stream = iter(range(1000))
    for step in range(steps):
        rows = [k % len(y) for k in itertools.islice(stream, batch)]
        w = w - rate * gradient(x, y, w, rows)
    return w


def fromiter_stream(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    stream = iter(range(1000))
    for step in range(steps):
        rows = np.fromiter(stream, int, count=batch) % len(y)
        w = w - rate * gradient(x, y, w, rows)
    return w


def membership_stream(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    stream = iter(range(1000))
    for step in range(steps):
        if step * 3 in stream:
            w = w - rate * gradient(x, y, w)
        else:
            w = w * 0.9
    return w


def views(x, y, steps, rate, batch, seed):
    everything = np.zeros(x.shape[1] + 1)
    w, bias = everything[:-1], everything[-1:]
    for step in range(steps):
        error = expit(x @ w + bias) - y
        w -= rate * x.T @ error / len(y)
        bias -= rate * error.mean()
    return everything


def tied_weights(x, y, steps, rate, batch, seed):
    layers = {"a": np.zeros(x.shape[1])}
    layers["b"] = layers["a"]
    for step in range(steps):
        layers["a"] -= rate * gradient(x, y, layers["b"])
    return layers


def closure_state(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    seen = []

    def decay():
        seen.append(1)
        return 1 / len(seen)

    for step in range(steps):
        w = w - rate * decay() * gradient(x, y, w)
    return w, len(seen)


def closure_nonlocal_dict(x, y, steps, rate, batch, seed):
    state = {"w": np.zeros(x.shape[1])}
    update = lambda g: state.__setitem__("w", state["w"] - rate * g)
    for step in range(steps):
        update(gradient(x, y, state["w"]))
    return state["w"]


def partial_state(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    add = functools.partial(np.add, w)
    for step in range(steps):
        add(-rate * gradient(x, y, w), out=w)
    return w


def sort_key(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    seen = []
    for step in range(steps):
        order = sorted(range(len(y)), key=lambda k: seen.append(k) or (k * 7 + len(seen)) % 13)
        w = w - rate * gradient(x, y, w, order[:batch])
    return w


def python_generator_object(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    own = random.Random(seed)
    for step in range(steps):
        rows = own.sample(range(len(y)), batch)
        w = w - rate * gradient(x, y, w, rows)
    return w


def python_random_shuffle(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    order = list(range(len(y)))
    for step in range(steps):
        random.shuffle(order)
        w = w - rate * gradient(x, y, w, order[:batch])
    return w


def scipy_random_state(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    own = np.random.RandomState(seed)
    for step in range(steps):
        mask = scipy.sparse.random(len(y), 1, density=0.3, random_state=own).toarray()[:, 0] > 0
        w = w - rate * gradient(x, y, w, mask)
    return w


def minimize_callback(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    trace = []
    for step in range(steps):
        found = scipy.optimize.minimize(lambda v: ((v - w) ** 2).sum() + v @ gradient(x, y, w), w,
                                        method="BFGS", options={"maxiter": 2}, callback=lambda v: trace.append(v.copy()))
        w = found.x
    return w, len(trace)


def apply_along(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    seen = []

    def noisy(row):
        seen.append(1)
        return row.sum() / len(seen)

    for step in range(steps):
        w = w - rate * gradient(x, y, w) + 0.01 * np.apply_along_axis(noisy, 0, x)
    return w


def ufunc_at(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    for step in range(steps):
        np.subtract.at(w, np.arange(len(w)), rate * gradient(x, y, w))
    return w


def flat_and_real(x, y, steps, rate, batch, seed):
    w = np.zeros((x.shape[1], 1))
    line = w.T.ravel()
    same = w.reshape(-1)
    for step in range(steps):
        same[...] = same - rate * gradient(x, y, w[:, 0])
    return w, line


def default_dict(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    counts = collections.defaultdict(int)
    for step in range(steps):
        counts[step % 3] += 1
        w = w - rate / counts[step % 3] * gradient(x, y, w)
    return w, dict(counts)


def setdefault_state(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    state = {}
    for step in range(steps):
        velocity = state.setdefault("v", np.zeros_like(w))
        velocity *= 0.9
        velocity += gradient(x, y, w)
        w = w - rate * velocity
    return w


@dataclasses.dataclass
class State:
    w: np.ndarray
    step: int = 0


def data_class(x, y, steps, rate, batch, seed):
    state = State(np.zeros(x.shape[1]))
    for step in range(steps):
        state = dataclasses.replace(state, w=state.w - rate / (state.step + 1) * gradient(x, y, state.w), step=state.step + 1)
    return state.w, state.step


def walrus(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    v = np.zeros(x.shape[1])
    for step in range(steps):
        w = w - rate * (v := 0.9 * v + gradient(x, y, w))
    return w, v


def operator_inplace(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    same = [w]
    for step in range(steps):
        operator.isub(same[0], rate * gradient(x, y, w))
    return w


def setattr_state(x, y, steps, rate, batch, seed):
    state = State(np.zeros(x.shape[1]))
    for step in range(steps):
        setattr(state, "w", state.w - rate * gradient(x, y, state.w))
    return state.w


def swap_lists(x, y, steps, rate, batch, seed):
    old, new = [np.zeros(x.shape[1])], [np.ones(x.shape[1])]
    for step in range(steps):
        new[0] = old[0] - rate * gradient(x, y, old[0])
        old, new = new, old
    return old[0], new[0]


def best_reference(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    best = w
    for step in range(steps):
        w -= rate * gradient(x, y, w)
        if step % 5 == 3:
            best = w.copy()
    return w, best


def make_callback_argument(x, y, seed):
    seen = []
    return seen.append, seen


def callback_argument(x, y, steps, rate, batch, seed, callback, seen):
    w = np.zeros(x.shape[1])
    for step in range(steps):
        w = w - rate / (1 + len(seen)) * gradient(x, y, w)
        callback(step)
    return w


def generator_default(x, y, steps, rate, batch, seed, own=np.random.default_rng(3)):
    w = np.zeros(x.shape[1])
    for step in range(steps):
        w = w - rate * gradient(x, y, w, own.integers(0, len(y), batch))
    return w


class Running:
    total = 0.0

    def __iadd__(self, value):
        self.total += value
        return self

    def __mul__(self, other):
        self.total += 1
        return self.total * other


def custom_iadd(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    running = Running()
    for step in range(steps):
        running += 1.0
        w = w - rate / running.total * gradient(x, y, w)
    return w


def custom_operator(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    running = Running()
    for step in range(steps):
        w = w - 0.05 * (running * gradient(x, y, w))
    return w


def cached_helper(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    copies = [copy.copy(w)]
    for step in range(steps):
        copies.append(copy.copy(copies[-1]))
        copies[-1] -= rate * gradient(x, y, copies[-2])
        copies = copies[-2:]
    return copies


def make_two_arguments_overlap(x, y, seed):
    w = np.zeros(12)
    return w, w[:6]


def two_arguments_overlap(x, y, steps, rate, batch, seed, w, half):
    for step in range(steps):
        w -= rate * gradient(x, y, w)
        half *= 0.9
    return w, half


def make_loop_over_loader(x, y, seed):
    return ([np.random.default_rng(seed + k).permutation(48)[:8] for k in range(12)],)


def loop_over_batches(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    stream = iter([np.random.default_rng(seed + k).permutation(48)[:8] for k in range(24)])
    for step in stream:
        w = w - rate * gradient(x, y, w, step)
        w = w - rate * gradient(x, y, w, next(stream))
    return w


def einsum_out(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    p = np.zeros(len(y))
    for step in range(steps):
        w = w - rate * x.T @ (expit(p) - y) / len(y)
        np.einsum("ij,j->i", x, w, out=p)
    return w


def cumsum_out(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    p = np.zeros(x.shape[1])
    for step in range(steps):
        w = w - rate * (gradient(x, y, w) + 0.1 * p)
        w.cumsum(0, None, p)
    return w


def fill_and_sort(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    noise = np.random.default_rng(seed).normal(size=12)
    for step in range(steps):
        w = w - rate * gradient(x, y, w) * noise
        np.random.default_rng(step).shuffle(noise)
        noise[:6].sort()
    return w
