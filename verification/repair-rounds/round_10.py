"""Round 10: the usual course projects and papers' code, written by other hands: many small styles."""
import collections
import itertools
import math
import random
from functools import partial, reduce
import numpy as np
from numpy.linalg import inv, norm, svd, qr, eigh, lstsq
from numpy.random import default_rng, rand, randint, randn, shuffle as np_shuffle
from random import choice, sample, uniform
from scipy.optimize import minimize, linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.special import expit, digamma, gammaln
from scipy.stats import multivariate_normal, norm as gaussian, bernoulli
from sklearn.base import clone
from sklearn.datasets import make_blobs
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.linear_model import Lasso, Perceptron, PassiveAggressiveClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

EPS = 1e-9
sigmoid = lambda z: 1 / (1 + np.exp(-z))
relu = lambda z: np.maximum(0, z)


def initialize(sizes):
    p = {}
    for l in range(1, len(sizes)):
        p["W" + str(l)] = randn(sizes[l], sizes[l - 1]) * 0.1
        p["b" + str(l)] = np.zeros((sizes[l], 1))
    return p


def forward(a, p):
    caches, L = [], len(p) // 2
    for l in range(1, L + 1):
        z = p[f"W{l}"] @ a + p[f"b{l}"]
        caches.append((a, z))
        a = sigmoid(z) if l == L else relu(z)
    return a, caches


def backward(out, y, caches, p):
    grads, m, L = {}, y.shape[1], len(caches)
    d = out - y
    for l in reversed(range(1, L + 1)):
        a, z = caches[l - 1]
        if l < L:
            d = d * (z > 0)
        grads[f"W{l}"], grads[f"b{l}"] = d @ a.T / m, d.sum(1, keepdims=True) / m
        d = p[f"W{l}"].T @ d
    return grads


def update(p, grads, rate):
    for k in p:
        p[k] = p[k] - rate * grads[k]
    return p


def coursera(x, y, steps, rate, batch, seed):
    p, costs = initialize([x.shape[1], 6, 1]), []
    for i in range(steps):
        out, caches = forward(x.T, p)
        costs.append(float(-np.mean(y * np.log(out + EPS) + (1 - y) * np.log(1 - out + EPS))))
        p = update(p, backward(out, y[None], caches, p), rate)
    return p, costs


def coursera_batches(x, y, steps, rate, batch, seed):
    p = initialize([x.shape[1], 6, 1])
    v = {k: np.zeros_like(a) for k, a in p.items()}
    idx = np.arange(len(x))
    for i in range(steps):
        np_shuffle(idx)
        for j in range(0, len(x), batch):
            b = idx[j:j + batch]
            out, caches = forward(x[b].T, p)
            g = backward(out, y[b][None], caches, p)
            for k in p:
                v[k] = 0.9 * v[k] + 0.1 * g[k]
                p[k] -= rate * v[k]
    return p


def kalman(x, y, steps, rate, batch, seed):
    m, P, Q, R = np.zeros(2), np.eye(2), 0.01 * np.eye(2), 0.1
    F, H, out = np.array([[1, .1], [0, 1]]), np.array([1.0, 0]), []
    for z in x[:, 0]:
        m, P = F @ m, F @ P @ F.T + Q
        S = H @ P @ H + R
        K = P @ H / S
        m, P = m + K * (z - H @ m), P - np.outer(K, H @ P)
        out.append(m[0])
    return np.array(out), P


def particle_filter(x, y, steps, rate, batch, seed):
    particles, weights, est = randn(50), np.ones(50) / 50, []
    for t in range(steps):
        particles += 0.1 * randn(50)
        weights *= gaussian.pdf(x[t, 0], particles, 1.0) + 1e-300
        weights /= weights.sum()
        if 1 / (weights ** 2).sum() < 40:
            particles = particles[np.random.choice(50, 50, p=weights)]
            weights.fill(1 / 50)
        est.append(particles @ weights)
    return est


def hmm_em(x, y, steps, rate, batch, seed):
    obs = (x[:, 0] > 0).astype(int)
    A, B, pi = np.array([[.7, .3], [.4, .6]]), np.array([[.6, .4], [.3, .7]]), np.array([.5, .5])
    for it in range(steps):
        T = len(obs)
        a, b, c = np.zeros((T, 2)), np.ones((T, 2)), np.zeros(T)
        a[0] = pi * B[:, obs[0]]
        c[0] = a[0].sum()
        a[0] /= c[0]
        for t in range(1, T):
            a[t] = a[t - 1] @ A * B[:, obs[t]]
            c[t] = a[t].sum()
            a[t] /= c[t]
        for t in range(T - 2, -1, -1):
            b[t] = A @ (B[:, obs[t + 1]] * b[t + 1]) / c[t + 1]
        g = a * b
        xi = sum(np.outer(a[t], B[:, obs[t + 1]] * b[t + 1]) * A / c[t + 1] for t in range(T - 1))
        pi, A = g[0], xi / xi.sum(1, keepdims=True)
        for k in (0, 1):
            B[:, k] = g[obs == k].sum(0) / g.sum(0)
    return A, B, pi


def lda_gibbs(x, y, steps, rate, batch, seed):
    docs = [[randint(10) for _ in range(8)] for _ in range(6)]
    z = [[randint(3) for _ in d] for d in docs]
    dt, tw, n = np.zeros((6, 3)), np.zeros((3, 10)), np.zeros(3)
    for d, doc in enumerate(docs):
        for i, w in enumerate(doc):
            dt[d, z[d][i]] += 1; tw[z[d][i], w] += 1; n[z[d][i]] += 1
    for sweep in range(steps):
        for d, doc in enumerate(docs):
            for i, w in enumerate(doc):
                k = z[d][i]
                dt[d, k] -= 1; tw[k, w] -= 1; n[k] -= 1
                p = (dt[d] + .1) * (tw[:, w] + .1) / (n + 1)
                k = np.random.multinomial(1, p / p.sum()).argmax()
                z[d][i] = k
                dt[d, k] += 1; tw[k, w] += 1; n[k] += 1
    return z, tw


def kmeans_plain(x, y, steps, rate, batch, seed):
    c = x[sample(range(len(x)), 3)]
    prev = None
    for _ in range(steps):
        labels = cdist(x, c).argmin(1)
        if prev is not None and (labels == prev).all():
            break
        prev = labels
        c = np.array([x[labels == k].mean(0) if (labels == k).any() else c[k] for k in range(3)])
    return c, labels


def nmf(x, y, steps, rate, batch, seed):
    v = np.abs(x)
    w, h = rand(len(v), 3), rand(3, v.shape[1])
    err = []
    for _ in range(steps):
        h *= (w.T @ v) / (w.T @ w @ h + EPS)
        w *= (v @ h.T) / (w @ h @ h.T + EPS)
        err.append(norm(v - w @ h))
    return w, h, err


def ista(x, y, steps, rate, batch, seed):
    L, w, z, t = norm(x, 2) ** 2, np.zeros(x.shape[1]), np.zeros(x.shape[1]), 1
    soft = lambda v, k: np.sign(v) * np.maximum(abs(v) - k, 0)
    for _ in range(steps):
        old = w.copy()
        w = soft(z - x.T @ (x @ z - y) / L, .1 / L)
        t0, t = t, (1 + math.sqrt(1 + 4 * t * t)) / 2
        z = w + (t0 - 1) / t * (w - old)
    return w


def admm(x, y, steps, rate, batch, seed):
    n = x.shape[1]
    z = u = np.zeros(n)
    m = inv(x.T @ x + np.eye(n))
    for _ in range(steps):
        w = m @ (x.T @ y + z - u)
        z = np.sign(w + u) * np.maximum(np.abs(w + u) - .1, 0)
        u = u + w - z
    return w, z, u


def coordinate_descent(x, y, steps, rate, batch, seed):
    w, r = np.zeros(x.shape[1]), y.copy()
    s = (x ** 2).sum(0)
    for _ in range(steps):
        for j in range(len(w)):
            old = w[j]
            rho = x[:, j] @ r + s[j] * old
            w[j] = np.sign(rho) * max(abs(rho) - 1, 0) / s[j]
            r -= x[:, j] * (w[j] - old)
    return w, r


def smo(x, y, steps, rate, batch, seed):
    t, a, b, K = 2 * y - 1, np.zeros(len(y)), 0.0, x @ x.T
    for _ in range(steps):
        for i in range(len(y)):
            Ei = (a * t) @ K[i] + b - t[i]
            if t[i] * Ei < -.001 and a[i] < 1 or t[i] * Ei > .001 and a[i] > 0:
                j = choice([k for k in range(len(y)) if k != i])
                Ej = (a * t) @ K[j] + b - t[j]
                ai, aj = a[i], a[j]
                lo, hi = (max(0, aj - ai), min(1, 1 + aj - ai)) if t[i] != t[j] else (max(0, ai + aj - 1), min(1, ai + aj))
                eta = 2 * K[i, j] - K[i, i] - K[j, j]
                if lo == hi or eta >= 0:
                    continue
                a[j] = np.clip(aj - t[j] * (Ei - Ej) / eta, lo, hi)
                a[i] = ai + t[i] * t[j] * (aj - a[j])
                b = b - Ei - t[i] * (a[i] - ai) * K[i, i] - t[j] * (a[j] - aj) * K[i, j]
    return a, b


def stacking(x, y, steps, rate, batch, seed):
    models = [GaussianNB(), DecisionTreeClassifier(max_depth=2, random_state=0), SVC(probability=False)]
    meta = np.zeros((len(x), len(models) * 4))
    for i, m in enumerate(models * 4):
        rows = randint(0, len(x), len(x))
        meta[:, i] = clone(m).fit(x[rows], y[rows]).predict(x)
    return meta


def same_models_refit(x, y, steps, rate, batch, seed):
    models, out = [Perceptron(), PassiveAggressiveClassifier(random_state=1)], []
    for i in range(steps):
        rows = randint(0, len(x), 20)
        rows[:2] = [y.argmin(), y.argmax()]
        for m in models:
            m.partial_fit(x[rows], y[rows], classes=(0, 1))
        out.append([m.score(x, y) for m in models])
    return out, models[0].coef_


def grid_search(x, y, steps, rate, batch, seed):
    table = []
    for C, gamma in itertools.product((.1, 1, 10), (.01, .1)):
        s = cross_val_score(SVC(C=C, gamma=gamma), x, y, cv=3)
        table.append(((C, gamma), s.mean()))
    table.sort(key=lambda t: t[1])
    return table


def active_learning(x, y, steps, rate, batch, seed):
    known = [int(y.argmin()), int(y.argmax())]
    rest = [i for i in range(len(x)) if i not in known]
    model = GaussianNB()
    for i in range(steps):
        model.fit(x[known], y[known])
        p = model.predict_proba(x[rest])[:, -1]
        k = rest.pop(int(np.abs(p - .5).argmin()))
        known.append(k)
    return known, rest, model.theta_


def self_training(x, y, steps, rate, batch, seed):
    label = y.copy()
    label[10:] = -1
    for i in range(steps):
        model = DecisionTreeClassifier(max_depth=2, random_state=i).fit(x[label >= 0], label[label >= 0])
        if (label < 0).sum() == 0:
            break
        pick = np.flatnonzero(label < 0)[:5]
        label[pick] = model.predict(x[pick])
    return label


def gp_optimize(x, y, steps, rate, batch, seed):
    X, Y = rand(3, 1), rand(3)
    for i in range(min(steps, 5)):
        gp = GaussianProcessRegressor(alpha=1e-3).fit(X, Y)
        c = rand(20, 1)
        m, s = gp.predict(c, return_std=True)
        best = c[np.argmax(m + s)]
        X, Y = np.vstack([X, best]), np.r_[Y, np.sin(3 * best)]
    return X, Y


def policy_gradient(x, y, steps, rate, batch, seed):
    theta, baseline = np.zeros((4, 2)), 0
    returns = collections.deque([], maxlen=5)
    for ep in range(steps):
        s, traj, done = 0, [], False
        while not done:
            p = np.exp(theta[s]) / np.exp(theta[s]).sum()
            a = np.random.choice(2, p=p)
            traj.append((s, a, p))
            s = s + 1 if a else max(s - 1, 0)
            done = s == 4 or len(traj) > 15
        G = -len(traj)
        for s, a, p in traj:
            g = -p
            g[a] += 1
            theta[s] += rate * (G - baseline) * g
        baseline += .1 * (G - baseline)
        returns.append(G)
    return theta, baseline, returns


def monte_carlo_tree(x, y, steps, rate, batch, seed):
    N, W = collections.Counter(), collections.defaultdict(float)
    for i in range(steps * 2):
        path, s = [], ()
        while len(s) < 4:
            s += (max((0, 1), key=lambda a: W[s + (a,)] / (N[s + (a,)] + 1) + math.sqrt(math.log(i + 2) / (N[s + (a,)] + 1)) + uniform(0, .01)),)
            path.append(s)
        r = sum(s) / 4 + random.random() / 10
        for s in path:
            N[s] += 1
            W[s] += r
    return dict(N), dict(W)


def autoencoder(x, y, steps, rate, batch, seed):
    rng = default_rng(seed)
    W1, W2 = rng.normal(size=(12, 3)) * .1, rng.normal(size=(3, 12)) * .1
    m = [np.zeros_like(W1), np.zeros_like(W2)]
    v = [np.zeros_like(W1), np.zeros_like(W2)]
    hist = {"loss": []}
    for t, rows in enumerate(np.split(rng.permutation(48), 12), 1):
        xb = x[rows]
        h = np.tanh(xb @ W1)
        d = h @ W2 - xb
        hist["loss"] += [float((d ** 2).mean())]
        g = [xb.T @ (d @ W2.T * (1 - h ** 2)), h.T @ d]
        for i, (p, gi) in enumerate(zip((W1, W2), g)):
            m[i] = .9 * m[i] + .1 * gi
            v[i] = .99 * v[i] + .01 * gi ** 2
            p -= rate * .1 * (m[i] / (1 - .9 ** t)) / (np.sqrt(v[i] / (1 - .99 ** t)) + 1e-8)
    return W1, W2, hist


def attention(x, y, steps, rate, batch, seed):
    q = randn(12) * .1
    f = lambda q: ((np.exp(x @ q) / np.exp(x @ q).sum() @ x)[0] - 1) ** 2
    for i in range(steps):
        g = np.array([(f(q + 1e-5 * e) - f(q - 1e-5 * e)) / 2e-5 for e in np.eye(12)])
        q -= rate * g
    return q


def spectral_deflation(x, y, steps, rate, batch, seed):
    u, s, vt = svd(x, full_matrices=False)
    rec = np.zeros_like(x)
    errs = []
    for ui, si, vi in zip(u.T, s, vt):
        rec += si * np.outer(ui, vi)
        errs.append(norm(x - rec))
    return errs, rec


def orthogonal_iteration(x, y, steps, rate, batch, seed):
    A, Q = x.T @ x, qr(randn(12, 3))[0]
    for i in range(steps):
        Q, R = qr(A @ Q)
    return Q, np.diag(R)


def ransac(x, y, steps, rate, batch, seed):
    best = {"n": 0, "w": None}
    for i in range(steps):
        rows = sample(range(len(x)), 13)
        w = lstsq(x[rows], y[rows], rcond=None)[0]
        n = int((np.abs(x @ w - y) < .5).sum())
        if n > best["n"]:
            best.update(n=n, w=w)
    return best


def multi_start(x, y, steps, rate, batch, seed):
    f, best = lambda w: float(((w ** 2 - 1) ** 2).sum()), None
    for i in range(steps):
        r = minimize(f, randn(3), method="Nelder-Mead", options={"maxiter": 20})
        if best is None or r.fun < best.fun:
            best = r
    return best.x, best.fun


def som(x, y, steps, rate, batch, seed):
    w = rand(4, 4, 12)
    grid = np.stack(np.meshgrid(range(4), range(4), indexing="ij"), -1)
    for i in range(steps):
        row = x[randint(len(x))]
        win = np.unravel_index(norm(w - row, axis=2).argmin(), (4, 4))
        h = np.exp(-((grid - win) ** 2).sum(-1) / 2)[..., None]
        w += rate * (1 - i / steps) * h * (row - w)
    return w


def hopfield(x, y, steps, rate, batch, seed):
    pats = np.sign(randn(2, 20))
    W = pats.T @ pats - 2 * np.eye(20)
    s = pats[0].copy()
    s[:6] *= -1
    e = []
    for i in range(steps):
        k = randint(20)
        s[k] = 1 if W[k] @ s >= 0 else -1
        e.append(-s @ W @ s / 2)
    return s, e


def rbm(x, y, steps, rate, batch, seed):
    v0 = (x > 0).astype(float)
    W, a, b = randn(12, 4) * .1, np.zeros(12), np.zeros(4)
    for i in range(steps):
        h0 = expit(v0 @ W + b)
        v1 = expit((h0 > rand(*h0.shape)) @ W.T + a)
        h1 = expit(v1 @ W + b)
        W += rate * (v0.T @ h0 - v1.T @ h1) / 48
        a += rate * (v0 - v1).mean(0)
        b += rate * (h0 - h1).mean(0)
    return W, a, b


def gan(x, y, steps, rate, batch, seed):
    g, d = {"a": 1.0, "b": 0.0}, {"w": .1, "c": 0.0}
    for i in range(steps):
        real, z = 3 + randn(16), randn(16)
        fake = g["a"] * z + g["b"]
        pr, pf = sigmoid(d["w"] * real + d["c"]), sigmoid(d["w"] * fake + d["c"])
        d["w"] += rate * (((1 - pr) * real).mean() - (pf * fake).mean())
        d["c"] += rate * ((1 - pr).mean() - pf.mean())
        pf = sigmoid(d["w"] * fake + d["c"])
        g["a"] += rate * ((1 - pf) * d["w"] * z).mean()
        g["b"] += rate * ((1 - pf) * d["w"]).mean()
    return g, d


def matching(x, y, steps, rate, batch, seed):
    p = np.random.permutation(12)
    src, R = x[:12, :2], np.eye(2)
    dst = src[p] @ np.array([[.98, -.2], [.2, .98]])
    for i in range(steps):
        r, c = linear_sum_assignment(cdist(src @ R, dst))
        u, _, vt = svd(src[r].T @ dst[c])
        new = u @ vt
        if np.allclose(new, R):
            break
        R = new
    return R, c


def ngram_perceptron(x, y, steps, rate, batch, seed):
    words = ["good film", "bad film", "great plot", "poor plot"]
    labels = [1, -1, 1, -1]
    w = collections.defaultdict(float)
    data = list(zip(words, labels))
    for ep in range(steps):
        random.shuffle(data)
        for text, t in data:
            feats = text.split()
            if t * sum(w[f] for f in feats) <= .5:
                for f in feats:
                    w[f] += rate * t
    return dict(w), data


def decision_stump_forest(x, y, steps, rate, batch, seed):
    forest = []
    for i in range(steps):
        cols = sample(range(12), 3)
        rows = randint(0, 48, 48)
        forest += [(cols, ExtraTreesRegressor(2, max_depth=2, random_state=randint(1000)).fit(x[rows][:, cols], y[rows]))]
    return reduce(lambda a, b: a + b, (m.predict(x[:, c]) for c, m in forest)) / len(forest)


def ewma_control(x, y, steps, rate, batch, seed):
    level, trend, season, out = x[0, 0], 0., list(x[:4, 1]), []
    for t, v in enumerate(x[:, 0]):
        last = level
        level = .5 * (v - season[t % 4]) + .5 * (level + trend)
        trend = .1 * (level - last) + .9 * trend
        season[t % 4] = .3 * (v - level) + .7 * season[t % 4]
        out.append(level + trend + season[(t + 1) % 4])
    return out


def vbem(x, y, steps, rate, batch, seed):
    alpha, m = np.ones(3), x[randint(0, 48, 3)]
    for i in range(steps):
        log = digamma(alpha) - digamma(alpha.sum()) - cdist(x, m, "sqeuclidean") / 2
        r = np.exp(log - log.max(1, keepdims=True))
        r /= r.sum(1, keepdims=True)
        alpha = 1 + r.sum(0)
        m = r.T @ x / alpha[:, None]
        elbo = gammaln(alpha).sum() - gammaln(alpha.sum())
    return alpha, m, elbo
