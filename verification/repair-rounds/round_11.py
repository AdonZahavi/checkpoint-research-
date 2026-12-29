"""Round 11: training code in classes, with the loop inside a method."""
import collections
import copy
import dataclasses
import functools
import itertools
import math
import random
import time
import typing

import numpy as np
from scipy.special import expit, softmax
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import SGDClassifier
from sklearn.tree import DecisionTreeRegressor
from sklearn.utils import check_random_state, gen_batches
from sklearn.utils.validation import check_X_y


def grad(x, y, w):
    return x.T @ (expit(x @ w) - y) / len(y)


def loss(x, y, w):
    return float(np.logaddexp(0, -(2 * y - 1) * (x @ w)).mean())


class LogisticGD(ClassifierMixin, BaseEstimator):
    def __init__(self, eta=0.5, n_iter=12, random_state=None):
        self.eta, self.n_iter, self.random_state = eta, n_iter, random_state

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        rng = np.random.RandomState(self.random_state)
        self.w_, self.b_ = rng.normal(scale=.01, size=X.shape[1]), 0.0
        self.losses_ = []
        for _ in range(self.n_iter):
            error = expit(X @ self.w_ + self.b_) - y
            self.w_ -= self.eta * X.T @ error / len(y)
            self.b_ -= self.eta * error.mean()
            self.losses_.append(loss(X, y, self.w_))
        return self

    def predict(self, X):
        return (X @ self.w_ + self.b_ > 0).astype(int)


def raschka_fit(x, y, steps, rate, batch, seed):
    m = LogisticGD(rate, steps, seed).fit(x, y)
    return m.w_, m.b_, m.losses_, m.predict(x)


class SGDPerceptron:
    def __init__(self, eta, n_iter, shuffle=True, seed=None):
        self.eta, self.n_iter, self.shuffle = eta, n_iter, shuffle
        self.w_initialized = False
        self.rgen = np.random.RandomState(seed)

    def fit(self, X, y):
        self._initialize_weights(X.shape[1])
        self.cost_ = []
        for i in range(self.n_iter):
            if self.shuffle:
                X, y = self._shuffle(X, y)
            cost = []
            for xi, target in zip(X, y):
                cost.append(self._update_weights(xi, target))
            self.cost_.append(sum(cost) / len(y))
        return self

    def _shuffle(self, X, y):
        r = self.rgen.permutation(len(y))
        return X[r], y[r]

    def _initialize_weights(self, m):
        self.w_ = self.rgen.normal(0, .01, 1 + m)
        self.w_initialized = True

    def _update_weights(self, xi, target):
        error = target - (xi @ self.w_[1:] + self.w_[0])
        self.w_[1:] += self.eta * error * xi
        self.w_[0] += self.eta * error
        return error ** 2 / 2


def adaline(x, y, steps, rate, batch, seed):
    m = SGDPerceptron(.01, steps, seed=seed).fit(x, y)
    return m.w_, m.cost_, m.rgen.rand()


class EarlyStopping:
    def __init__(self, patience=2):
        self.patience, self.best, self.bad, self.kept = patience, math.inf, 0, None

    def __call__(self, value, w):
        if value < self.best - 1e-3:
            self.best, self.bad, self.kept = value, 0, copy.deepcopy(w)
            return False
        self.bad += 1
        return self.bad >= self.patience


class CosineRate:
    def __init__(self, top, n):
        self.top, self.n, self.t = top, n, 0

    @property
    def now(self):
        return self.top * (1 + math.cos(math.pi * self.t / self.n)) / 2

    def step(self):
        self.t += 1


class Batches:
    def __init__(self, x, y, size, seed=None):
        self.x, self.y, self.size, self.rng = x, y, size, np.random.default_rng(seed)

    def __len__(self):
        return math.ceil(len(self.x) / self.size)

    def __iter__(self):
        order = self.rng.permutation(len(self.x))
        for k in range(len(self)):
            rows = order[k * self.size:(k + 1) * self.size]
            yield self.x[rows], self.y[rows]


@dataclasses.dataclass
class Config:
    rate: float
    epochs: int
    batch: int = 8
    clip: typing.Optional[float] = 1.0
    tags: list = dataclasses.field(default_factory=list)


class Trainer:
    def __init__(self, config, batches, valid):
        self.config, self.batches, self.valid = config, batches, valid
        self.w = np.zeros(batches.x.shape[1])
        self.rate = CosineRate(config.rate, config.epochs)
        self.stop, self.epoch, self.log = EarlyStopping(), 0, collections.defaultdict(list)
        self.hooks = {"after_epoch": [self.note]}

    def note(self, **values):
        for k, v in values.items():
            self.log[k].append(v)

    def run_epoch(self):
        total = 0
        for a, b in self.batches:
            g = grad(a, b, self.w)
            if self.config.clip:
                g *= min(1, self.config.clip / (np.linalg.norm(g) + 1e-9))
            self.w -= self.rate.now * g
            total += loss(a, b, self.w)
        return total / len(self.batches)

    def fit(self):
        for self.epoch in range(self.epoch, self.config.epochs):
            value = self.run_epoch()
            self.rate.step()
            valid = loss(*self.valid, self.w)
            for hook in self.hooks["after_epoch"]:
                hook(train=value, valid=valid, rate=self.rate.now)
            if self.stop(valid, self.w):
                break
        return self.stop.kept

    def fit_plain(self):
        for epoch in range(self.config.epochs):
            value = self.run_epoch()
            self.rate.step()
            self.note(train=value, rate=self.rate.now)
        return self.w


def trainer_plain(x, y, steps, rate, batch, seed):
    t = Trainer(Config(rate, steps, batch), Batches(x[:32], y[:32], batch, seed), (x[32:], y[32:]))
    return t.fit_plain(), dict(t.log), t.rate.t, t.batches.rng.random()


def trainer_outside(x, y, steps, rate, batch, seed):
    t = Trainer(Config(rate, steps, batch), Batches(x[:32], y[:32], batch, seed), (x[32:], y[32:]))
    for step in range(steps):
        value = t.run_epoch()
        t.rate.step()
        if t.stop(value, t.w):
            break
    return t.w, t.stop.kept, t.stop.bad, step


class Env:
    def __init__(self, seed=None):
        self.rng, self.s, self.t = random.Random(seed), 0, 0

    def reset(self):
        self.s, self.t = self.rng.randint(0, 1), 0
        return self.s

    def step(self, a):
        self.t += 1
        self.s = min(4, max(0, self.s + (1 if a and self.rng.random() < .8 else -1)))
        return self.s, float(self.s == 4), self.s == 4 or self.t >= 12, {}


class QAgent:
    def __init__(self, n, rate):
        self.q, self.rate, self.eps = np.zeros((n, 2)), rate, 1.0

    def act(self, s):
        return np.random.randint(2) if np.random.rand() < self.eps else int(self.q[s].argmax())

    def learn(self, s, a, r, new, done):
        self.q[s, a] += self.rate * (r + (0 if done else .9 * self.q[new].max()) - self.q[s, a])

    def train(self, env, episodes):
        returns = []
        for ep in range(episodes):
            s, done, total = env.reset(), False, 0
            while not done:
                a = self.act(s)
                new, r, done, _ = env.step(a)
                self.learn(s, a, r, new, done)
                s, total = new, total + r
            self.eps *= .9
            returns.append(total)
        return returns


def gym_agent(x, y, steps, rate, batch, seed):
    agent, env = QAgent(5, rate), Env(seed)
    out = agent.train(env, steps)
    return agent.q, out, agent.eps, env.rng.random()


def gym_function(x, y, steps, rate, batch, seed):
    agent, env, s, total = QAgent(5, rate), Env(seed), 0, []
    s = env.reset()
    for step in range(steps * 5):
        a = agent.act(s)
        new, r, done, info = env.step(a)
        agent.learn(s, a, r, new, done)
        s = env.reset() if done else new
        total.append((s, r))
    return agent.q, total


class GradientBooster(BaseEstimator):
    def __init__(self, n=12, rate=.3, subsample=.7, random_state=None):
        self.n, self.rate, self.subsample, self.random_state = n, rate, subsample, random_state

    def fit(self, X, y):
        rng = check_random_state(self.random_state)
        self.trees_, self.base_ = [], y.mean()
        f = np.full(len(y), self.base_)
        self.path_ = np.empty(self.n)
        for m in range(self.n):
            mask = rng.uniform(size=len(y)) < self.subsample
            t = DecisionTreeRegressor(max_depth=2, random_state=rng.randint(1 << 30)).fit(X[mask], (y - f)[mask])
            f += self.rate * t.predict(X)
            self.trees_.append(t)
            self.path_[m] = ((y - f) ** 2).mean()
        return self

    def predict(self, X):
        return self.base_ + self.rate * sum(t.predict(X) for t in self.trees_)


def booster(x, y, steps, rate, batch, seed):
    m = GradientBooster(steps, rate, random_state=seed).fit(x, y)
    return m.predict(x), m.path_


def booster_global_random(x, y, steps, rate, batch, seed):
    m = GradientBooster(steps, rate).fit(x, y)
    return m.predict(x), m.path_


class Network:
    def __init__(self, sizes, seed):
        rng = np.random.default_rng(seed)
        self.weights = [rng.normal(size=(a, b)) * .3 for a, b in zip(sizes, sizes[1:])]
        self.biases = [np.zeros(b) for b in sizes[1:]]
        self.num_layers, self.evaluations = len(sizes), []

    def backprop(self, x, y):
        zs, acts = [], [x]
        for w, b in zip(self.weights, self.biases):
            zs.append(acts[-1] @ w + b)
            acts.append(expit(zs[-1]))
        d, gw, gb = acts[-1] - y, [None] * len(zs), [None] * len(zs)
        for l in range(1, self.num_layers):
            if l > 1:
                d = d @ self.weights[-l + 1].T * expit(zs[-l]) * (1 - expit(zs[-l]))
            gw[-l], gb[-l] = acts[-l - 1].T @ d / len(x), d.mean(0)
        return gw, gb

    def SGD(self, data, epochs, size, eta, test=None):
        n = len(data)
        for j in range(epochs):
            random.shuffle(data)
            for batch in [data[k:k + size] for k in range(0, n, size)]:
                gw, gb = self.backprop(np.array([a for a, _ in batch]), np.array([[b] for _, b in batch]))
                self.weights = [w - eta * g for w, g in zip(self.weights, gw)]
                self.biases = [b - eta * g for b, g in zip(self.biases, gb)]
            if test:
                self.evaluations.append(self.evaluate(test))

    def evaluate(self, test):
        a = np.array([a for a, _ in test])
        for w, b in zip(self.weights, self.biases):
            a = expit(a @ w + b)
        return int(((a[:, 0] > .5) == [b for _, b in test]).sum())


def nielsen(x, y, steps, rate, batch, seed):
    data, net = list(zip(x, y)), Network([12, 5, 1], seed)
    net.SGD(data[:36], steps, batch, rate, data[36:])
    return net.weights, net.biases, net.evaluations


class Particle:
    def __init__(self, d):
        self.x, self.v = [random.uniform(-1, 1) for _ in range(d)], [0.0] * d
        self.best, self.value = list(self.x), math.inf

    def evaluate(self, f):
        now = f(self.x)
        if now < self.value:
            self.best, self.value = self.x[:], now

    def move(self, top):
        for i in range(len(self.x)):
            self.v[i] = .5 * self.v[i] + random.random() * (self.best[i] - self.x[i]) + random.random() * (top[i] - self.x[i])
            self.x[i] += self.v[i]


class Swarm:
    def __init__(self, f, d, n):
        self.f, self.top, self.value = f, None, math.inf
        self.particles = [Particle(d) for _ in range(n)]

    def optimize(self, steps):
        for i in range(steps):
            for p in self.particles:
                p.evaluate(self.f)
                if p.value < self.value:
                    self.top, self.value = list(p.best), p.value
            for p in self.particles:
                p.move(self.top)
        return self.top


def swarm(x, y, steps, rate, batch, seed):
    s = Swarm(lambda p: sum((v - .3) ** 2 for v in p), 3, 5)
    return s.optimize(steps), s.value, [p.v for p in s.particles]


class Individual:
    def __init__(self, genes=None):
        self.genes = genes or [random.randint(0, 1) for _ in range(12)]
        self._fitness = None

    @property
    def fitness(self):
        if self._fitness is None:
            self._fitness = sum(self.genes) + random.random() * .01
        return self._fitness

    def __lt__(self, other):
        return self.fitness < other.fitness

    def cross(self, other):
        k = random.randrange(1, 12)
        return Individual(self.genes[:k] + other.genes[k:])

    def mutate(self):
        self.genes[random.randrange(12)] ^= 1
        self._fitness = None
        return self


def evolution_objects(x, y, steps, rate, batch, seed):
    people = [Individual() for _ in range(6)]
    for step in range(steps):
        people = sorted(people, reverse=True)[:3]
        while len(people) < 6:
            people.append(people[0].cross(random.choice(people[1:3])).mutate())
    return [(p.genes, p._fitness) for p in people]


def evolution_max(x, y, steps, rate, batch, seed):
    people, tops = [Individual() for _ in range(6)], []
    for step in range(steps):
        top = max(people)
        tops.append(top.fitness)
        people[step % 6] = copy.deepcopy(top).mutate()
    return tops, [p.genes for p in people]


class Meter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = self.sum = self.count = 0

    def update(self, v, n=1):
        self.val, self.sum, self.count = v, self.sum + v * n, self.count + n

    avg = property(lambda self: self.sum / max(1, self.count))

    def __str__(self):
        return f"{self.val:.3f} ({self.avg:.3f})"


def imagenet_style(x, y, steps, rate, batch, seed):
    w, best, lines = np.zeros(12), 0, []
    times, losses = Meter(), Meter()
    end = time.time()
    batches = Batches(x, y, batch, seed)
    for epoch in range(steps):
        lr = rate * (.1 ** (epoch // 5))
        losses.reset()
        for i, (a, b) in enumerate(batches):
            w -= lr * grad(a, b, w)
            losses.update(loss(a, b, w), len(b))
            times.update(time.time() - end)
            end = time.time()
        score = ((x @ w > 0) == y).mean()
        is_best, best = score > best, max(score, best)
        lines.append(f"{epoch}: {losses}{'*' if is_best else ''}")
    return w, lines, times.count


class Momentum:
    def __init__(self, params, rate):
        self.groups = [{"params": list(params), "rate": rate}]
        self.state = {}

    def step(self, grads):
        for group in self.groups:
            for p, g in zip(group["params"], grads):
                v = self.state.setdefault(id(p), np.zeros_like(p))
                v *= .9
                v += g
                p -= group["rate"] * v


def state_by_id(x, y, steps, rate, batch, seed):
    w, b = np.zeros(12), np.zeros(1)
    optimizer = Momentum([w, b], rate)
    for step in range(steps):
        g = grad(x, y, w)
        optimizer.step([g, g[:1]])
    return w, b, len(optimizer.state)


class Embedding:
    def __init__(self, words, d):
        self.index = {w: i for i, w in enumerate(words)}
        self.table = np.random.normal(size=(len(words), d))

    def __getitem__(self, w):
        return self.table[self.index[w]]

    def __setitem__(self, w, v):
        self.table[self.index[w]] = v


def embeddings(x, y, steps, rate, batch, seed):
    e = Embedding("abcd", 3)
    for step in range(steps):
        a, b = random.sample("abcd", 2)
        g = expit(e[a] @ e[b]) - (a < b)
        e[a] -= rate * g * e[b]
        e[b] = e[b] - rate * g * e[a]
    return e.table


def beam(x, y, steps, rate, batch, seed):
    logits = np.random.normal(size=(5, 5))
    beams = [([0], 0.0)]
    for step in range(steps):
        new = []
        for tokens, score in beams:
            p = np.log(softmax(logits[tokens[-1]]))
            new += [(tokens + [k], score + float(p[k])) for k in range(5)]
        beams = sorted(new, key=lambda t: -t[1] / len(t[0]))[:3]
        logits[beams[0][0][-1]] *= .9
    return beams


def sklearn_minibatches(x, y, steps, rate, batch, seed):
    model, rng, scores = SGDClassifier(average=True, random_state=0), check_random_state(None), []
    for epoch in range(steps):
        order = rng.permutation(len(x))
        for rows in gen_batches(len(x), batch):
            model.partial_fit(x[order[rows]], y[order[rows]], classes=np.unique(y))
        scores.append(model.decision_function(x).sum())
    return model.coef_, scores


class Recorder:
    def __init__(self):
        self.calls = []

    def watch(self, f):
        @functools.wraps(f)
        def g(*a):
            self.calls.append(len(a))
            return f(*a)
        return g


def recorded(x, y, steps, rate, batch, seed):
    r, w = Recorder(), np.zeros(12)
    step_function = r.watch(grad)
    for step in range(steps):
        w = w - rate * step_function(x, y, w)
    return w, r.calls


def moving_window(x, y, steps, rate, batch, seed):
    window, out = np.zeros(5), []
    pointer = itertools.cycle(range(5))
    for step in range(steps):
        window[next(pointer)] = x[step, 0]
        out.append(np.median(window))
    return out


WHERE = {"raschka_fit": "LogisticGD.fit", "adaline": "SGDPerceptron.fit", "trainer_plain": "Trainer.fit_plain",
         "gym_agent": "QAgent.train", "booster": "GradientBooster.fit", "booster_global_random": "GradientBooster.fit",
         "nielsen": "Network.SGD", "swarm": "Swarm.optimize"}


def noisy(f):
    @functools.wraps(f)
    def g(*a):
        return f(*a) + .01 * np.random.normal()
    return g


@noisy
def noisy_gradient(x, y, w):
    return grad(x, y, w)


def in_place(f):
    @functools.wraps(f)
    def g(x, y, w):
        w *= .99
        return f(x, y, w)
    return g


@in_place
def decayed_gradient(x, y, w):
    return grad(x, y, w)


def decorated_random(x, y, steps, rate, batch, seed):
    w = np.zeros(12)
    for step in range(steps):
        w = w - rate * noisy_gradient(x, y, w)
    return w


def decorated_in_place(x, y, steps, rate, batch, seed):
    w, start = np.zeros(12), np.ones(12)
    for step in range(steps):
        w = w - rate * decayed_gradient(x, y, start)
    return w, start
