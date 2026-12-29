"""Round 7: training loops as people write them, without tricks on purpose."""
import collections
import dataclasses
import math
import random
import numpy as np
import scipy.linalg
import scipy.optimize
import scipy.sparse
from scipy.special import expit, logsumexp, softmax
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import SGDClassifier, LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import KFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from sklearn.utils import check_random_state, resample, shuffle


def grad(x, y, w):
    return x.T @ (expit(x @ w) - y) / len(y)


class Layer:
    def __init__(self, n, m, rng):
        self.w, self.b = rng.normal(size=(n, m)) * 0.1, np.zeros(m)
        self.vw, self.vb = np.zeros_like(self.w), np.zeros_like(self.b)

    def __call__(self, x):
        self.x = x
        return x @ self.w + self.b

    def backward(self, g):
        self.gw, self.gb = self.x.T @ g / len(g), g.mean(0)
        return g @ self.w.T


class ReLU:
    def __call__(self, x):
        self.mask = x > 0
        return x * self.mask

    def backward(self, g):
        return g * self.mask


class Net:
    def __init__(self, layers):
        self.layers, self.training = layers, True

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def backward(self, g):
        for layer in reversed(self.layers):
            g = layer.backward(g)

    def parameters(self):
        for layer in self.layers:
            if isinstance(layer, Layer):
                yield layer.w, layer.gw, layer.vw
                yield layer.b, layer.gb, layer.vb


def network(x, y, steps, rate, batch, seed):
    rng = np.random.default_rng(seed)
    net = Net([Layer(x.shape[1], 8, rng), ReLU(), Layer(8, 1, rng)])
    history = []
    for epoch in range(steps):
        order = rng.permutation(len(x))
        for k in range(0, len(x), batch):
            rows = order[k:k + batch]
            out = net.forward(x[rows])[:, 0]
            net.backward((expit(out) - y[rows])[:, None])
            for p, g, v in net.parameters():
                v *= 0.9
                v -= rate * g
                p += v
        history.append(log_loss(y, expit(net.forward(x)[:, 0])))
    return [layer.w for layer in net.layers if hasattr(layer, "w")], history


class Dropout:
    def __init__(self, p):
        self.p = p

    def __call__(self, x):
        self.mask = np.random.rand(*x.shape) > self.p
        return x * self.mask

    def backward(self, g):
        return g * self.mask


def network_dropout(x, y, steps, rate, batch, seed):
    rng = np.random.default_rng(seed)
    layers = [Layer(x.shape[1], 8, rng), Dropout(0.3), Layer(8, 1, rng)]
    for step in range(steps):
        h = x
        for layer in layers:
            h = layer(h)
        g = (expit(h[:, 0]) - y)[:, None]
        for layer in layers[::-1]:
            g = layer.backward(g)
        for layer in layers:
            if hasattr(layer, "gw"):
                layer.w -= rate * layer.gw
                layer.b -= rate * layer.gb
    return layers[0].w, layers[2].w


class Scheduler:
    def __init__(self, optimizer):
        self.optimizer, self.n = optimizer, 0

    def step(self):
        self.n += 1
        self.optimizer.rate *= 0.95


class Momentum:
    def __init__(self, params, rate):
        self.params, self.rate = params, rate
        self.state = collections.defaultdict(lambda: 0.0)

    def step(self, grads):
        for k, (p, g) in enumerate(zip(self.params, grads)):
            self.state[k] = 0.9 * self.state[k] + g
            p -= self.rate * self.state[k]


def scheduler(x, y, steps, rate, batch, seed):
    w, b = np.zeros(x.shape[1]), np.zeros(1)
    optimizer = Momentum([w, b], rate)
    schedule = Scheduler(optimizer)
    for step in range(steps):
        e = expit(x @ w + b) - y
        optimizer.step([x.T @ e / len(y), np.array([e.mean()])])
        schedule.step()
    return w, b, optimizer.rate


@dataclasses.dataclass
class State:
    w: np.ndarray
    step: int = 0
    best: float = math.inf
    log: list = dataclasses.field(default_factory=list)


def dataclass_state(x, y, steps, rate, batch, seed):
    state = State(np.zeros(x.shape[1]))
    for _ in range(steps):
        loss = log_loss(y, expit(x @ state.w))
        state.log.append(loss)
        state.best = min(state.best, loss)
        state = dataclasses.replace(state, w=state.w - rate * grad(x, y, state.w), step=state.step + 1)
    return dataclasses.astuple(state)


def sgd_partial_fit(x, y, steps, rate, batch, seed):
    model, scaler = SGDClassifier(loss="log_loss", random_state=seed), StandardScaler()
    scores = []
    for epoch in range(steps):
        a, b = shuffle(x, y, random_state=epoch)
        for k in range(0, len(a), batch):
            scaler.partial_fit(a[k:k + batch])
            model.partial_fit(scaler.transform(a[k:k + batch]), b[k:k + batch], classes=[0, 1])
        scores.append(model.score(scaler.transform(x), y))
    return model.coef_, scores


def mini_batch_kmeans(x, y, steps, rate, batch, seed):
    model = MiniBatchKMeans(3, random_state=np.random.RandomState(seed), n_init=1)
    for step in range(steps):
        rows = np.random.choice(len(x), 30)
        model.partial_fit(x[rows])
    return model.cluster_centers_, model.inertia_


def warm_start_mlp(x, y, steps, rate, batch, seed):
    model = MLPClassifier((4,), random_state=np.random.RandomState(seed))
    losses = []
    for step in range(steps):
        model.partial_fit(x, y, [0, 1])
        losses.append(model.loss_)
    return model.coefs_, losses


def bagging(x, y, steps, rate, batch, seed):
    models, votes = [], np.zeros(len(x))
    for step in range(steps):
        a, b = resample(x, y)
        models.append(DecisionTreeRegressor(max_depth=2).fit(a, b))
        votes += models[-1].predict(x)
    return votes / len(models), [m.tree_.threshold for m in models]


def boosting(x, y, steps, rate, batch, seed):
    f, trees, rng = np.full(len(y), y.mean(), float), [], check_random_state(seed)
    for step in range(steps):
        rows = rng.rand(len(y)) < 0.7
        tree = DecisionTreeRegressor(max_depth=2, random_state=rng).fit(x[rows], (y - expit(f))[rows])
        trees.append(tree)
        f += rate * tree.predict(x)
    return f, sum(t.predict(x) for t in trees)


def adaboost(x, y, steps, rate, batch, seed):
    s, weights, alphas, stumps = 2 * y - 1, np.full(len(y), 1 / len(y)), [], []
    for step in range(steps):
        best = (np.inf,)
        for j in range(x.shape[1]):
            for t in np.quantile(x[:, j], [0.25, 0.5, 0.75]):
                for sign in (1, -1):
                    error = weights[np.where(x[:, j] > t, sign, -sign) != s].sum()
                    if error < best[0]:
                        best = error, j, t, sign
        error, j, t, sign = best
        alpha = 0.5 * np.log((1 - error) / error)
        weights *= np.exp(-alpha * s * np.where(x[:, j] > t, sign, -sign))
        weights /= weights.sum()
        alphas.append(alpha), stumps.append(best)
    return alphas, stumps


def cross_validation(x, y, steps, rate, batch, seed):
    scores, best = {}, None
    folds = KFold(steps, shuffle=True, random_state=seed)
    for k, (train, test) in enumerate(folds.split(x)):
        model = LogisticRegression(C=0.1 * (k + 1)).fit(x[train], y[train])
        scores[k] = model.score(x[test], y[test])
        if best is None or scores[k] > best[0]:
            best = scores[k], model
    return scores, best[1].coef_


def gaussian_mixture(x, y, steps, rate, batch, seed):
    rng = np.random.default_rng(seed)
    n, d = x.shape
    mean, var, prior = x[rng.choice(n, 3)], np.ones((3, d)), np.full(3, 1 / 3)
    bound = []
    for step in range(steps):
        log = np.log(prior) - 0.5 * (((x[:, None] - mean) ** 2 / var) + np.log(var)).sum(2)
        bound.append(logsumexp(log, axis=1).sum())
        r = softmax(log, axis=1)
        nk = r.sum(0) + 1e-9
        prior = nk / n
        mean = r.T @ x / nk[:, None]
        var = r.T @ x ** 2 / nk[:, None] - mean ** 2 + 1e-6
        if step and abs(bound[-1] - bound[-2]) < 1e-9:
            break
    return mean, var, prior, bound


def metropolis(x, y, steps, rate, batch, seed):
    rng = np.random.default_rng(seed)
    log_p = lambda w: -np.logaddexp(0, -(2 * y - 1) * (x @ w)).sum() - w @ w
    w = np.zeros(x.shape[1])
    now, accepted, chain = log_p(w), 0, np.empty((steps, len(w)))
    for step in range(steps):
        new = w + 0.05 * rng.standard_normal(len(w))
        there = log_p(new)
        if math.log(rng.random()) < there - now:
            w, now, accepted = new, there, accepted + 1
        chain[step] = w
    return chain, accepted


def genetic(x, y, steps, rate, batch, seed):
    random.seed(seed)
    people = [[random.gauss(0, 1) for _ in range(x.shape[1])] for _ in range(8)]
    fit = lambda p: float(((x @ np.array(p) > 0) == y).mean())
    for generation in range(steps):
        people.sort(key=fit, reverse=True)
        parents = people[:4]
        children = []
        while len(children) < 4:
            a, b = random.sample(parents, 2)
            cut = random.randrange(len(a))
            child = a[:cut] + b[cut:]
            child[random.randrange(len(child))] += random.gauss(0, 0.3)
            children.append(child)
        people[4:] = children
    return people


def simulated_annealing(x, y, steps, rate, batch, seed):
    order, heat = list(range(12)), 1.0
    cost = lambda o: sum(float(((x[a] - x[b]) ** 2).sum()) for a, b in zip(o, o[1:]))
    now = cost(order)
    best = list(order), now
    for step in range(steps):
        i, j = sorted(random.sample(range(12), 2))
        order[i:j] = reversed(order[i:j])
        there = cost(order)
        if there < now or random.random() < math.exp((now - there) / heat):
            now = there
        else:
            order[i:j] = order[i:j][::-1]
        if now < best[1]:
            best = order[:], now
        heat *= 0.9
    return order, best


def q_learning(x, y, steps, rate, batch, seed):
    q, epsilon, rewards = collections.defaultdict(lambda: [0.0, 0.0]), 1.0, []
    for episode in range(steps):
        s, total = 0, 0
        for t in range(10):
            a = random.randrange(2) if random.random() < epsilon else int(q[s][1] > q[s][0])
            new = max(0, min(5, s + (1 if a else -1)))
            r = float(new == 5)
            q[s][a] += rate * (r + 0.9 * max(q[new]) - q[s][a])
            s, total = new, total + r
        epsilon = max(0.1, epsilon * 0.9)
        rewards.append(total)
    return dict(q), rewards


class Replay:
    def __init__(self, size):
        self.memory = collections.deque(maxlen=size)

    def push(self, *item):
        self.memory.append(item)

    def sample(self, n):
        return random.sample(self.memory, n)

    def __len__(self):
        return len(self.memory)


def deep_q(x, y, steps, rate, batch, seed):
    replay, w, target = Replay(20), np.zeros((2, x.shape[1])), np.zeros((2, x.shape[1]))
    for step in range(steps * 3):
        s, new = x[step % len(x)], x[(step + 1) % len(x)]
        a = int(np.argmax(w @ s)) if np.random.rand() > 0.3 else np.random.randint(2)
        replay.push(s, a, float(y[step % len(y)] == a), new)
        if len(replay) >= 4:
            for s, a, r, new in replay.sample(4):
                w[a] += rate * 0.1 * (r + 0.9 * (target @ new).max() - w[a] @ s) * s
        if step % 5 == 0:
            target[:] = w
    return w, target


def als_sparse(x, y, steps, rate, batch, seed):
    r = scipy.sparse.random(20, 15, 0.3, random_state=seed, format="csr")
    c = r.tocsc()
    rng = np.random.RandomState(seed)
    u, v = rng.rand(20, 3), rng.rand(15, 3)
    for step in range(steps):
        for a, b, m in ((u, v, r), (v, u, c.T.tocsr())):
            for i in range(len(a)):
                j = m.indices[m.indptr[i]:m.indptr[i + 1]]
                a[i] = np.linalg.solve(b[j].T @ b[j] + 0.1 * np.eye(3), b[j].T @ m.data[m.indptr[i]:m.indptr[i + 1]])
    return u, v


def word_vectors(x, y, steps, rate, batch, seed):
    text = "the cat sat on the mat and the dog sat on the cat".split()
    names = {w: k for k, w in enumerate(dict.fromkeys(text))}
    vectors = {w: np.random.normal(size=4) for w in names}
    for epoch in range(steps):
        for a, b in zip(text, text[1:]):
            other = random.choice(text)
            for w, label in ((b, 1), (other, 0)):
                g = expit(vectors[a] @ vectors[w]) - label
                vectors[a] -= rate * g * vectors[w]
                vectors[w] -= rate * g * vectors[a]
    return vectors


def recurrent(x, y, steps, rate, batch, seed):
    rng = np.random.default_rng(seed)
    p = {"u": rng.normal(size=(5, 1)) * .1, "w": rng.normal(size=(5, 5)) * .1, "v": rng.normal(size=(1, 5)) * .1}
    memory = {k: np.zeros_like(v) for k, v in p.items()}
    h0 = np.zeros((5, 1))
    for step in range(steps):
        s = x[step % len(x)][:, None, None]
        hs, loss, g = [h0], 0, {k: np.zeros_like(v) for k, v in p.items()}
        for t in range(len(s) - 1):
            hs.append(np.tanh(p["u"] @ s[t] + p["w"] @ hs[-1]))
        d = np.zeros((5, 1))
        for t in reversed(range(len(s) - 1)):
            e = p["v"] @ hs[t + 1] - s[t + 1]
            loss += e.item() ** 2
            g["v"] += e @ hs[t + 1].T
            d = (p["v"].T @ e + d) * (1 - hs[t + 1] ** 2)
            g["u"] += d @ s[t].T
            g["w"] += d @ hs[t].T
            d = p["w"].T @ d
        for k in p:
            np.clip(g[k], -1, 1, out=g[k])
            memory[k] += g[k] ** 2
            p[k] -= rate * 0.1 * g[k] / np.sqrt(memory[k] + 1e-8)
        h0 = hs[-1]
    return p, h0


def early_stopping(x, y, steps, rate, batch, seed):
    a, v, b, c = train_test_split(x, y, random_state=seed)
    w, best, wait, kept = np.zeros(x.shape[1]), np.inf, 0, None
    for epoch in range(steps * 3):
        rate_now = rate * 3 / (1 + 0.1 * epoch)
        w -= rate_now * grad(a, b, w)
        loss = log_loss(c, expit(v @ w))
        if loss < best - 1e-4:
            best, wait, kept = loss, 0, w.copy()
        else:
            wait += 1
            if wait >= 3:
                break
    return kept, best, epoch


def line_search(x, y, steps, rate, batch, seed):
    w, f = np.zeros(x.shape[1]), lambda w: np.logaddexp(0, -(2 * y - 1) * (x @ w)).mean()
    pairs = collections.deque(maxlen=3)
    g = grad(x, y, w)
    for step in range(steps):
        d = -g
        for s, q in reversed(pairs):
            d = d - (s @ d) / (s @ q) * q
        t = 1.0
        while f(w + t * d) > f(w) + 1e-4 * t * (g @ d):
            t /= 2
            if t < 1e-8:
                break
        new = w + t * d
        after = grad(x, y, new)
        pairs.append((new - w, after - g))
        w, g = new, after
    return w, list(pairs)


def gibbs(x, y, steps, rate, batch, seed):
    rng = np.random.default_rng(seed)
    spins = rng.choice([-1, 1], size=(6, 6))
    energy = np.zeros(steps)
    for sweep in range(steps):
        for i, j in np.ndindex(spins.shape):
            near = spins[i - 1, j] + spins[(i + 1) % 6, j] + spins[i, j - 1] + spins[i, (j + 1) % 6]
            spins[i, j] = 1 if rng.random() < expit(near) else -1
        energy[sweep] = -(spins * np.roll(spins, 1, 0)).sum()
    return spins, energy


def bayesian_search(x, y, steps, rate, batch, seed):
    tried, values = [], []
    grid = np.linspace(0, 1, 30)
    f = lambda t: math.sin(5 * t) + 0.1 * random.random()
    for step in range(steps):
        if len(tried) < 2:
            t = random.random()
        else:
            a = np.array(tried)
            k = np.exp(-20 * (a[:, None] - a) ** 2) + 1e-3 * np.eye(len(a))
            ks = np.exp(-20 * (grid[:, None] - a) ** 2)
            c = scipy.linalg.cho_factor(k)
            t = float(grid[np.argmax(ks @ scipy.linalg.cho_solve(c, values))]) + random.uniform(-.1, .1)
        tried.append(t)
        values.append(f(t))
    return tried, values


def federated(x, y, steps, rate, batch, seed):
    clients = [{"x": a, "y": b, "w": np.zeros(x.shape[1]), "seen": 0}
               for a, b in zip(np.array_split(x, 4), np.array_split(y, 4))]
    server = np.zeros(x.shape[1])
    for step in range(steps):
        chosen = random.sample(clients, 2)
        for client in chosen:
            client["w"] = server.copy()
            for _ in range(3):
                client["w"] -= rate * grad(client["x"], client["y"], client["w"])
            client["seen"] += 1
        server = np.mean([c["w"] for c in chosen], axis=0)
    return server, [c["seen"] for c in clients]


def grid_with_models(x, y, steps, rate, batch, seed):
    results = []
    for depth in range(1, steps + 1):
        model = DecisionTreeRegressor(max_depth=depth % 4 + 1, splitter="random").fit(x, y)
        results.append({"depth": depth, "score": model.score(x, y)})
    return sorted(results, key=lambda r: -r["score"])


def swarm(x, y, steps, rate, batch, seed):
    rng = np.random.default_rng(seed)
    f = lambda p: ((p - 1) ** 2).sum(1)
    pos, vel = rng.normal(size=(6, 3)), np.zeros((6, 3))
    own, own_f = pos.copy(), f(pos)
    top = own[own_f.argmin()]
    for step in range(steps):
        r1, r2 = rng.random((2, 6, 1))
        vel[:] = 0.7 * vel + r1 * (own - pos) + r2 * (top - pos)
        pos += vel
        now = f(pos)
        better = now < own_f
        own[better], own_f[better] = pos[better], now[better]
        top = own[own_f.argmin()]
    return top, own_f, pos


def evolution_strategy(x, y, steps, rate, batch, seed):
    mean, sigma, archive = np.zeros(4), 1.0, []
    for step in range(steps):
        noise = np.random.randn(8, 4)
        scores = np.array([-((mean + sigma * n - 1) ** 2).sum() for n in noise])
        archive.extend(zip(scores.tolist(), map(tuple, noise)))
        archive.sort(reverse=True)
        del archive[5:]
        ranks = scores.argsort().argsort() / 7 - 0.5
        mean += rate * noise.T @ ranks / sigma
        sigma *= 0.97
    return mean, sigma, archive


class Trainer:
    def __init__(self, x, y, rate):
        self.x, self.y, self.rate, self.w = x, y, rate, np.zeros(x.shape[1])
        self.callbacks, self.history = [], {"loss": []}

    def fit_step(self):
        self.w -= self.rate * grad(self.x, self.y, self.w)
        loss = log_loss(self.y, expit(self.x @ self.w))
        self.history["loss"].append(loss)
        for callback in self.callbacks:
            callback(self)


def trainer_callbacks(x, y, steps, rate, batch, seed):
    trainer, seen = Trainer(x, y, rate), []
    trainer.callbacks += [lambda t: seen.append(len(t.history["loss"])), lambda t: setattr(t, "rate", t.rate * 0.9)]
    for step in range(steps):
        trainer.fit_step()
    return trainer.w, trainer.rate, seen


def ensemble_of_nets(x, y, steps, rate, batch, seed):
    ws = np.random.normal(size=(3, x.shape[1]))
    average = ws.mean(0)
    for step in range(steps):
        for k, w in enumerate(ws):
            w -= rate * grad(x, y, w) + 0.01 * np.random.normal(size=w.shape)
        average += (ws.mean(0) - average) / (step + 2)
    return ws, average


def curriculum(x, y, steps, rate, batch, seed):
    pool = list(range(len(x)))
    random.shuffle(pool)
    easy, w = [], np.zeros(x.shape[1])
    for step in range(steps):
        for _ in range(3):
            easy.append(pool.pop())
        w = w - rate * grad(x[easy], y[easy], w)
    return w, easy, len(pool)


def power_method(x, y, steps, rate, batch, seed):
    a = x.T @ x
    vectors, values = [], []
    for k in range(min(steps, 6)):
        v = np.random.normal(size=len(a))
        for _ in range(20):
            v = a @ v
            v /= np.linalg.norm(v)
        value = v @ a @ v
        a -= value * np.outer(v, v)
        vectors.append(v), values.append(value)
    return vectors, values


def main_like(x, y, steps, rate, batch, seed):
    config = {"rate": rate, "decay": 0.95}
    w = np.zeros(x.shape[1])
    results = {"loss": [], "best": None}
    for epoch in range(steps):
        config["rate"] *= config["decay"]
        w -= config["rate"] * grad(x, y, w)
        loss = float(log_loss(y, expit(x @ w)))
        results["loss"].append(loss)
        if results["best"] is None or loss < results["best"][0]:
            results["best"] = (loss, w.copy())
        print(f"epoch {epoch}: loss {loss:.3f}")
    return results, config
