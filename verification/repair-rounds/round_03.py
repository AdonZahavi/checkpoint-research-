import collections
import contextlib
import copy
import functools
import itertools
import random
import types
import numpy as np
import scipy.stats
import scipy.sparse.linalg
from scipy.special import expit


def gradient(x, y, w, rows=slice(None)):
    return x[rows].T @ (expit(x[rows] @ w) - y[rows]) / len(y[rows])


class Loader:
    def __init__(self, count, size, seed):
        self.count, self.size, self.random = count, size, np.random.default_rng(seed)

    def __iter__(self):
        order = self.random.permutation(self.count)
        return iter([order[k:k + self.size] for k in range(0, self.count, self.size)])


class Shuffled:
    """An iterator over batches that starts again by itself."""
    def __init__(self, count, size):
        self.count, self.size, self.left = count, size, []

    def __iter__(self):
        return self

    def __next__(self):
        if not self.left:
            order = list(range(self.count))
            random.shuffle(order)
            self.left = [order[k:k + self.size] for k in range(0, self.count, self.size)]
        return self.left.pop()


def epoch(x, y, w, loader, rate):
    for rows in loader:
        w = w - rate * gradient(x, y, w, rows)
    return w


def helper_epoch(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    loader = Loader(len(y), batch, seed)
    for step in range(steps):
        w = epoch(x, y, w, loader, rate)
    return w


def make_helper_epoch_argument(x, y, seed):
    return (Loader(len(y), 8, seed),)


def helper_epoch_argument(x, y, steps, rate, batch, seed, loader):
    w = np.zeros(x.shape[1])
    for step in range(steps):
        w = epoch(x, y, w, loader, rate)
    return w


def build(count, size, seed):
    return Loader(count, size, seed)


def factory(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    loader = build(len(y), batch, seed)
    for step in range(steps):
        for rows in loader:
            w = w - rate * gradient(x, y, w, rows)
    return w


def loaders_in_dict(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    loaders = {"train": Loader(len(y), batch, seed), "valid": Loader(len(y), batch, seed + 1)}
    for step in range(steps):
        for rows in loaders["train"]:
            w = w - rate * gradient(x, y, w, rows)
    return w


def make_dict_argument(x, y, seed):
    return ({"train": Loader(len(y), 8, seed)},)


def dict_argument(x, y, steps, rate, batch, seed, loaders):
    w = np.zeros(x.shape[1])
    for step in range(steps):
        for rows in loaders["train"]:
            w = w - rate * gradient(x, y, w, rows)
    return w


def make_list_of_loaders(x, y, seed):
    return ([Loader(len(y), 24, seed), Loader(len(y), 24, seed + 1)],)


def list_of_loaders(x, y, steps, rate, batch, seed, loaders):
    w = np.zeros(x.shape[1])
    for step in range(steps):
        for loader in loaders:
            for rows in loader:
                w = w - rate * gradient(x, y, w, rows)
    return w


def zip_two(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    first, second = Loader(len(y), batch, seed), Loader(len(y), batch, seed + 1)
    for step in range(steps):
        for a, b in zip(first, second):
            w = w - rate * (gradient(x, y, w, a) + gradient(x, y, w, b))
    return w


def make_zip_arguments(x, y, seed):
    return Loader(len(y), 8, seed), Loader(len(y), 8, seed + 1)


def zip_arguments(x, y, steps, rate, batch, seed, first, second):
    w = np.zeros(x.shape[1])
    for step in range(steps):
        for k, (a, b) in enumerate(zip(first, second)):
            w = w - rate * (gradient(x, y, w, a) + gradient(x, y, w, b))
    return w


def next_of_iterator(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    batches = Shuffled(len(y), batch)
    for step in range(steps):
        w = w - rate * gradient(x, y, w, next(batches))
    return w


def make_next_argument(x, y, seed):
    return (Shuffled(len(y), 8),)


def next_argument(x, y, steps, rate, batch, seed, batches):
    w = np.zeros(x.shape[1])
    for step in range(steps):
        w = w - rate * gradient(x, y, w, next(batches))
    return w


def loop_over_iterator(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    batches = Shuffled(len(y), batch)
    count = 0
    for step in batches:
        w = w - rate * gradient(x, y, w, step)
        count += 1
        if count == steps:
            break
    return w


def loop_over_islice(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    batches = Shuffled(len(y), batch)
    for step in itertools.islice(batches, steps):
        w = w - rate * gradient(x, y, w, step)
    return w, batches.left


class Trainer:
    def __init__(self, x, y, rate, loader):
        self.x, self.y, self.rate, self.loader = x, y, rate, loader
        self.w = np.zeros(x.shape[1])
        self.history = []

    def train_epoch(self):
        for rows in self.loader:
            self.w = self.w - self.rate * gradient(self.x, self.y, self.w, rows)
        self.history.append(float(self.w.sum()))


def trainer_object(x, y, steps, rate, batch, seed):
    trainer = Trainer(x, y, rate, Loader(len(y), batch, seed))
    for step in range(steps):
        trainer.train_epoch()
    return trainer.w, trainer.history


def make_trainer_argument(x, y, seed):
    return (Trainer(x, y, 0.6, Loader(len(y), 8, seed)),)


def trainer_argument(x, y, steps, rate, batch, seed, self):
    for step in range(steps):
        for rows in self.loader:
            self.w = self.w - self.rate * gradient(self.x, self.y, self.w, rows)
    return self.w


def make_trainer_local_name(x, y, seed):
    return (Trainer(x, y, 0.6, Loader(len(y), 8, seed)),)


def trainer_local_name(x, y, steps, rate, batch, seed, self):
    loader = self.loader
    w = np.zeros(x.shape[1])
    for step in range(steps):
        for rows in loader:
            w = w - rate * gradient(x, y, w, rows)
    return w


class Noise:
    def __init__(self, scale):
        self.scale = scale

    def __call__(self, value):
        return value + self.scale * np.random.normal(size=np.shape(value))


def callable_object(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    noise = Noise(0.01)
    for step in range(steps):
        w = noise(w - rate * gradient(x, y, w))
    return w


def map_callable(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    noise = Noise(0.01)
    for step in range(steps):
        w, = map(noise, [w - rate * gradient(x, y, w)])
    return w


def transforms(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    steps_ = [Noise(0.01), np.tanh]
    for step in range(steps):
        rows = x
        for f in steps_:
            rows = f(rows)
        w = w - rate * gradient(rows, y, w)
    return w


def compose_reduce(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    noise = Noise(0.01)
    for step in range(steps):
        w = functools.reduce(lambda v, f: f(v), [noise, noise], w - rate * gradient(x, y, w))
    return w


@contextlib.contextmanager
def temporarily(settings, name, value):
    old = settings[name]
    settings[name] = value
    try:
        yield
    finally:
        settings[name] = old * 0.9


def context_function(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    settings = {"rate": rate}
    for step in range(steps):
        now = settings["rate"]
        with temporarily(settings, "rate", 0.0):
            w = w - now * gradient(x, y, w)
    return w


class Average:
    def __init__(self):
        self.total, self.count = 0.0, 0

    def update(self, value):
        self.total += value
        self.count += 1

    def mean(self):
        return self.total / max(self.count, 1)


def meter(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    average = Average()
    for step in range(steps):
        w = w - rate / (1 + average.mean()) * gradient(x, y, w)
        average.update(float(abs(w).mean()))
    return w, average.count


def make_meter_argument(x, y, seed):
    return (Average(),)


def meter_argument(x, y, steps, rate, batch, seed, average):
    w = np.zeros(x.shape[1])
    for step in range(steps):
        w = w - rate / (1 + average.mean()) * gradient(x, y, w)
        average.update(float(abs(w).mean()))
    return w


class Sampler:
    def __init__(self, count):
        self.count, self.position = count, 0

    def index(self, size):
        self.position += size
        return np.arange(self.position, self.position + size) % self.count


def make_sampler_argument(x, y, seed):
    return (Sampler(len(y)),)


def sampler_argument(x, y, steps, rate, batch, seed, sampler):
    w = np.zeros(x.shape[1])
    for step in range(steps):
        w = w - rate * gradient(x, y, w, sampler.index(batch))
    return w


def draw(sampler, batch):
    return sampler.index(batch)


def sampler_in_helper(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    sampler = Sampler(len(y))
    for step in range(steps):
        w = w - rate * gradient(x, y, w, draw(sampler, batch))
    return w


class Data:
    def __init__(self, x, y):
        self.x, self.y = x, y

    def __getitem__(self, k):
        return self.x[k] + np.random.normal(size=self.x.shape[1]), self.y[k]


def sample(dataset, k):
    a, b = dataset[k]
    return a, b


def dataset_in_helper(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    dataset = Data(x, y)
    for step in range(steps):
        a, b = sample(dataset, step)
        w = w - rate * a * (expit(a @ w) - b)
    return w


def dataset_comprehension(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    dataset = Data(x, y)
    for step in range(steps):
        rows = [dataset[k] for k in range(step, step + 4)]
        a, b = map(np.array, zip(*rows))
        w = w - rate * a.T @ (expit(a @ w) - b) / 4
    return w


def namespace(x, y, steps, rate, batch, seed):
    state = types.SimpleNamespace(w=np.zeros(x.shape[1]), loader=Loader(len(y), batch, seed))
    for step in range(steps):
        for rows in state.loader:
            state.w = state.w - rate * gradient(x, y, state.w, rows)
    return state.w


def frozen_distribution(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    noise = scipy.stats.norm(0, 0.01)
    for step in range(steps):
        w = w - rate * gradient(x, y, w) + noise.rvs(size=len(w))
    return w


def scipy_generator_argument(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    own = np.random.default_rng(seed)
    for step in range(steps):
        w = w - rate * gradient(x, y, w) + scipy.stats.norm.rvs(0, 0.01, len(w), random_state=own)
    return w


def linear_operator(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    calls = []

    def product(v):
        calls.append(1)
        return x.T @ (x @ v) + (1 + 0.01 * len(calls)) * v

    operator = scipy.sparse.linalg.LinearOperator((len(w), len(w)), matvec=product, dtype=float)
    for step in range(steps):
        w = w - rate * scipy.sparse.linalg.cg(operator, gradient(x, y, w), maxiter=3)[0]
    return w, len(calls)


def vectorized(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    seen = []
    f = np.vectorize(lambda v: v / (1 + 0.01 * (seen.append(1) or len(seen))), otypes=[float])
    for step in range(steps):
        w = f(w - rate * gradient(x, y, w))
    return w


def reused_buffer(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    history = collections.deque([np.zeros_like(w) for _ in range(3)], maxlen=3)
    for step in range(steps):
        oldest = history.popleft()
        oldest[:] = gradient(x, y, w)
        history.append(oldest)
        w = w - rate * sum(history) / 3
    return w


def snapshot_reference(x, y, steps, rate, batch, seed):
    model = {"w": np.zeros(x.shape[1])}
    best, best_loss = model, 1e9
    for step in range(steps):
        model["w"] = model["w"] - rate * gradient(x, y, model["w"])
        loss = float(abs(model["w"]).sum()) * (-1) ** step
        if loss < best_loss:
            best, best_loss = copy.copy(model), loss
    return model, best


def inner_function_loader(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    loader = Loader(len(y), batch, seed)

    def one_epoch(v):
        for rows in loader:
            v = v - rate * gradient(x, y, v, rows)
        return v

    for step in range(steps):
        w = one_epoch(w)
    return w


def while_inside(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    stream = iter(Loader(100 * len(y), batch, seed))
    for step in range(steps):
        k = 0
        while k < 3:
            w = w - rate * gradient(x, y, w, next(stream) % len(y))
            k += 1
    return w


def reset_when_empty(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    loader = Loader(len(y), 20, seed)
    stream = iter(loader)
    for step in range(steps):
        try:
            rows = next(stream)
        except StopIteration:
            stream = iter(loader)
            rows = next(stream)
        w = w - rate * gradient(x, y, w, rows)
    return w


def make_reset_argument(x, y, seed):
    return (Loader(len(y), 20, seed),)


def reset_argument(x, y, steps, rate, batch, seed, loader):
    w = np.zeros(x.shape[1])
    stream = iter(loader)
    for step in range(steps):
        rows = next(stream, None)
        if rows is None:
            stream = iter(loader)
            rows = next(stream)
        w = w - rate * gradient(x, y, w, rows)
    return w


def permutation_reused(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    for step in range(steps):
        order = np.random.permutation(len(y))
        for k in range(0, len(y), batch):
            w = w - rate * gradient(x, y, w, order[k:k + batch])
    return w


def choice_by_name(x, y, steps, rate, batch, seed):
    from numpy.random import randint
    w = np.zeros(x.shape[1])
    pick = np.random.choice
    for step in range(steps):
        w = w - rate * gradient(x, y, w, pick(len(y), batch))
        w = w - rate * gradient(x, y, w, randint(0, len(y), batch))
    return w
