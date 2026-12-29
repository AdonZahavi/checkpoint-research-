import copy
import collections
import itertools
import random
import numpy as np
import scipy.linalg
import scipy.special
from numpy.linalg import norm
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.linear_model import SGDClassifier
from sklearn.cluster import MiniBatchKMeans
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.utils import check_random_state, shuffle, resample
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import log_loss
from scipy.special import expit


def gradient(x, y, w, rows=slice(None)):
    return x[rows].T @ (expit(x[rows] @ w) - y[rows]) / len(y[rows])


def sklearn_partial_fit(x, y, steps, rate, batch, seed):
    model = SGDClassifier(random_state=seed)
    for step in range(steps):
        rows = np.random.randint(0, len(y), batch)
        model.partial_fit(x[rows], y[rows], classes=[0.0, 1.0])
    return model.coef_, model.t_


def sklearn_mini_kmeans(x, y, steps, rate, batch, seed):
    model = MiniBatchKMeans(3, random_state=np.random.RandomState(seed), n_init=1, batch_size=16)
    for step in range(steps):
        model.partial_fit(x[(step * batch) % 24:][:16])
    return model.cluster_centers_


def sklearn_shuffle(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    for step in range(steps):
        a, b = shuffle(x, y)
        w = w - rate * gradient(a[:batch], b[:batch], w)
    return w


def sklearn_shuffle_own(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    own = check_random_state(seed)
    for step in range(steps):
        a, b = resample(x, y, random_state=own)
        w = w - rate * gradient(a[:batch], b[:batch], w)
    return w


def shuffle_split(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    split = ShuffleSplit(n_splits=2, random_state=np.random.RandomState(seed))
    for step in range(steps):
        for train, _ in split.split(x):
            w = w - rate * gradient(x, y, w, train)
    return w


def kfold_shuffle(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    folds = KFold(3, shuffle=True)
    for step in range(steps):
        for train, _ in folds.split(x):
            w = w - rate * gradient(x, y, w, train)
    return w


def scaler_online(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    scaler = StandardScaler()
    for step in range(steps):
        rows = np.arange(step * 4, step * 4 + batch) % len(y)
        z = scaler.partial_fit(x[rows]).transform(x)
        w = w - rate * gradient(z, y, w)
    return w, scaler.mean_


def boosting(x, y, steps, rate, batch, seed):
    trees, total = [], np.zeros(len(y))
    for step in range(steps):
        tree = DecisionTreeRegressor(max_depth=2, max_features=3).fit(x, y - expit(total))
        total += rate * tree.predict(x)
        trees.append(tree)
    return total, len(trees)


def warm_forest(x, y, steps, rate, batch, seed):
    own = np.random.default_rng(seed)
    trees = []
    for step in range(steps):
        rows = own.choice(len(y), len(y))
        trees += [DecisionTreeRegressor(random_state=int(own.integers(1000))).fit(x[rows], y[rows])]
    return np.mean([t.predict(x) for t in trees], axis=0)


def adam(x, y, steps, rate, batch, seed):
    params = {"w": np.zeros(x.shape[1]), "b": np.zeros(1)}
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(p) for k, p in params.items()}
    for step in range(1, steps + 1):
        error = expit(x @ params["w"] + params["b"]) - y
        grads = {"w": x.T @ error / len(y), "b": error.mean(keepdims=True)}
        for k in params:
            m[k] = 0.9 * m[k] + 0.1 * grads[k]
            v[k] = 0.999 * v[k] + 0.001 * grads[k] ** 2
            params[k] -= rate * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(v[k] / (1 - 0.999 ** step)) + 1e-8)
    return params


def ema_and_best(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    average = w.copy()
    best, best_loss, bad = None, np.inf, 0
    for step in range(steps):
        w -= rate * gradient(x, y, w)
        average *= 0.9
        average += 0.1 * w
        loss = log_loss(y, expit(x @ average)) + 0.01 * (step - 5) ** 2
        if loss < best_loss:
            best, best_loss, bad = average.copy(), loss, 0
        else:
            bad += 1
            if bad > 3:
                break
    return best, best_loss, step


class Layer:
    def __init__(self, n, m, random):
        self.w = random.normal(size=(n, m)) * 0.1
        self.cache = None

    def forward(self, x):
        self.cache = x
        return np.tanh(x @ self.w)

    def backward(self, g):
        g = g * (1 - np.tanh(self.cache @ self.w) ** 2)
        self.grad = self.cache.T @ g
        return g @ self.w.T


class Net:
    def __init__(self, sizes, seed):
        own = np.random.default_rng(seed)
        self.layers = [Layer(a, b, own) for a, b in zip(sizes, sizes[1:])]
        self.training = True

    def __iter__(self):
        return iter(self.layers)

    def __call__(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, g):
        for layer in reversed(self.layers):
            g = layer.backward(g)


class SGD:
    def __init__(self, net, rate):
        self.net, self.rate, self.steps = net, rate, 0
        self.state = collections.defaultdict(float)

    def step(self):
        self.steps += 1
        for k, layer in enumerate(self.net):
            self.state[k] = 0.9 * self.state[k] + layer.grad
            layer.w -= self.rate * self.state[k]


class Decay:
    def __init__(self, optimizer):
        self.optimizer = optimizer

    def step(self):
        self.optimizer.rate *= 0.9


def network(x, y, steps, rate, batch, seed):
    net = Net([x.shape[1], 6, 1], seed)
    optimizer = SGD(net, 0.05)
    decay = Decay(optimizer)
    for step in range(steps):
        for k in np.split(np.random.permutation(len(y)), 6):
            out = net(x[k])[:, 0]
            net.backward((out - y[k])[:, None] / len(k))
            optimizer.step()
        decay.step()
    return [layer.w for layer in net], optimizer.rate


def make_network_argument(x, y, seed):
    net = Net([x.shape[1], 6, 1], seed)
    optimizer = SGD(net, 0.05)
    return net, optimizer, Decay(optimizer)


def network_argument(x, y, steps, rate, batch, seed, net, optimizer, decay):
    for step in range(steps):
        out = net(x)[:, 0]
        net.backward((out - y)[:, None] / len(y))
        optimizer.step()
        decay.step()
    return [layer.w for layer in net], optimizer.rate


def network_parts(x, y, steps, rate, batch, seed):
    net = Net([x.shape[1], 6, 1], seed)
    for step in range(steps):
        out = net(x)[:, 0]
        net.backward((out - y)[:, None] / len(y))
        for layer in net:
            layer.w -= 0.05 * layer.grad
    return [layer.w for layer in net]


def gibbs(x, y, steps, rate, batch, seed):
    state = np.zeros(6)
    total = np.zeros(6)
    for step in range(steps):
        for k in range(len(state)):
            state[k] = np.random.normal(0.5 * (state.sum() - state[k]) / 6, 1)
        total += state
    return total / steps


def metropolis(x, y, steps, rate, batch, seed):
    w, accepted, chain = np.zeros(x.shape[1]), 0, []
    logp = lambda v: -np.logaddexp(0, -(2 * y - 1) * (x @ v)).sum() - v @ v
    now = logp(w)
    for step in range(steps):
        proposal = w + 0.1 * np.random.standard_normal(len(w))
        new = logp(proposal)
        if np.log(random.random()) < new - now:
            w, now = proposal, new
            accepted += 1
        chain.append(w)
    return np.array(chain), accepted


def evolution(x, y, steps, rate, batch, seed):
    population = [np.random.normal(size=x.shape[1]) for _ in range(8)]
    score = lambda w: float(np.logaddexp(0, -(2 * y - 1) * (x @ w)).sum())
    for step in range(steps):
        population.sort(key=score)
        parents = population[:4]
        population = parents + [p + 0.1 * np.random.normal(size=len(p)) for p in parents]
    return population[0], score(population[0])


def replay_buffer(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    memory = collections.deque(maxlen=20)
    for step in range(steps):
        memory.extend((x[k], y[k]) for k in range(step * 4 % 40, step * 4 % 40 + 4))
        a, b = zip(*random.sample(memory, min(len(memory), 4)))
        w = w - rate * gradient(np.array(a), np.array(b), w)
    return w


def lbfgs_history(x, y, steps, rate, batch, seed):
    w, s, t = np.zeros(x.shape[1]), [], []
    g = gradient(x, y, w)
    for step in range(steps):
        q, alphas = g.copy(), []
        for a, b in zip(reversed(s), reversed(t)):
            alphas.append((a @ q) / (a @ b))
            q -= alphas[-1] * b
        for a, b, alpha in zip(s, t, reversed(alphas)):
            q += (alpha - (b @ q) / (a @ b)) * a
        new = w - rate * q
        after = gradient(x, y, new)
        s.append(new - w); t.append(after - g)
        if len(s) > 3:
            s.pop(0); t.pop(0)
        w, g = new, after
    return w


def coordinate_residual(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    residual = y.copy()
    order = np.arange(len(w))
    for step in range(steps):
        np.random.shuffle(order)
        for k in order:
            old = w[k]
            w[k] = np.sign(x[:, k] @ residual + old) * max(abs(x[:, k] @ residual / 48 + old) - 0.01, 0)
            residual -= (w[k] - old) * x[:, k]
    return w, residual


def window_view(x, y, steps, rate, batch, seed):
    signal = np.random.normal(size=30)
    windows = sliding_window_view(signal, 5)
    for step in range(steps):
        signal[step + 5] = windows[step].mean() + windows.sum() * 0.001
    return signal


def two_optimizers(x, y, steps, rate, batch, seed):
    a, b = np.zeros(x.shape[1]), np.ones(x.shape[1])
    groups = [{"p": a, "rate": rate}, {"p": b, "rate": rate / 2}]
    for step in range(steps):
        g = gradient(x, y, a * b)
        for group, other in zip(groups, [b, a]):
            group["p"] -= group["rate"] * g * other
            group["rate"] *= 0.95
    return a, b, groups[0]["rate"]


def curriculum_sort(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    order = np.arange(len(y))
    for step in range(steps):
        order = order[np.argsort(abs(x[order] @ w), kind="stable")]
        order[:4] = order[:4][::-1]
        w = w - rate * gradient(x, y, w, order[:batch])
    return w


def qr_iteration(x, y, steps, rate, batch, seed):
    a = x.T @ x
    q = np.eye(len(a))
    for step in range(steps):
        u, r = np.linalg.qr(a)
        a = r @ u
        q = q @ u
    return a, q


def lu_overwrite(x, y, steps, rate, batch, seed):
    a = x.T @ x + np.eye(x.shape[1])
    b = np.ones(x.shape[1])
    for step in range(steps):
        b = scipy.linalg.solve(a, b, overwrite_b=True) + 0.1
        scipy.linalg.blas.daxpy(b, b, a=0.5)
    return b


def daxpy_in_place(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    for step in range(steps):
        scipy.linalg.blas.daxpy(gradient(x, y, w), w, a=-rate)
    return w


def method_out(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    p = np.zeros(len(y))
    for step in range(steps):
        w = w - rate * x.T @ (p - y) / len(y)
        np.matmul(x, w, p)
        expit(p, p)
        p.clip(0.1, 0.9, p)
    return w


def structured(x, y, steps, rate, batch, seed):
    table = np.zeros(3, dtype=[("w", float, 4), ("n", int)])
    weights = table["w"]
    for step in range(steps):
        table["n"] += 1
        weights[step % 3] += rate * step
    return table


def masked_and_nested(x, y, steps, rate, batch, seed):
    state = {"layers": [{"w": np.zeros(4)} for _ in range(3)], "log": []}
    layers = state["layers"]
    for step in range(steps):
        for layer in layers:
            layer["w"][step % 4] += norm(layer["w"]) + rate
        state["log"].append(sum(layer["w"].sum() for layer in layers))
    return state


def generator_spawn(x, y, steps, rate, batch, seed):
    own = np.random.default_rng(seed)
    w = np.zeros(x.shape[1])
    for step in range(steps):
        child, = own.spawn(1)
        w = w - rate * gradient(x, y, w, child.integers(0, len(y), batch))
    return w


def seed_sequence(x, y, steps, rate, batch, seed):
    source = np.random.SeedSequence(seed)
    w = np.zeros(x.shape[1])
    for step in range(steps):
        own = np.random.default_rng(source.spawn(1)[0])
        w = w - rate * gradient(x, y, w, own.integers(0, len(y), batch))
    return w


def grid(x, y, steps, rate, batch, seed):
    results = {}
    for step in itertools.product([0.1, 0.5, 1.0], [2, 4], ["a", "b"]):
        w = np.zeros(x.shape[1])
        for _ in range(step[1]):
            w = w - step[0] * gradient(x, y, w, np.random.randint(0, len(y), batch))
        results[step] = float(w.sum())
    return results


def dict_items(x, y, steps, rate, batch, seed):
    parts = {k: np.full(3, float(k)) for k in range(10)}
    total = np.zeros(3)
    for step in parts.values():
        step += total
        total = total + step
    return parts, total
