"""Deterministic data preparation, training arguments, and independent model checks."""
import math
import warnings

import numpy as np
from scipy.special import expit
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, load_iris, make_moons
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, adjusted_rand_score, log_loss, r2_score
from sklearn.mixture import GaussianMixture
from sklearn.naive_bayes import MultinomialNB
from scipy.special import logsumexp
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def bayes_case(dataset, seed, steps):
    """Word counts: synthetic documents (2 overlapping topics, 40-word vocabulary, about 12 words each) at
    256/2048/8192 rows, or the digits images (8x8 pixel counts 0-16, 10 classes) as "real".
    No scaling: Naive Bayes needs counts. Same 75/25 stratified split as the other models."""
    rng = np.random.default_rng(seed)
    if dataset == "real":
        x, labels = load_digits(return_X_y=True)
    else:
        rows = int(dataset)
        labels = rng.choice(2, size=rows, p=[0.4, 0.6])
        shared = rng.dirichlet(np.ones(40))
        topics = 0.7 * shared + 0.3 * rng.dirichlet(np.ones(40), size=2)
        x = rng.multinomial(rng.poisson(12, size=rows) + 1, topics[labels]).astype(float)
    x, xt, labels, yt = train_test_split(x, labels, test_size=0.25, stratify=labels,
                                          random_state=seed)
    classes = int(labels.max()) + 1
    size = -(-len(x) // steps)
    args = (x, labels, np.zeros((classes, x.shape[1])), np.zeros(classes), steps, size)
    return args, xt, yt


def bayes_probabilities(state, x):
    """sklearn MultinomialNB.predict_proba from the counts (alpha=1, fit_prior=True)."""
    feature_count, class_count = state
    smoothed = feature_count + 1.0
    word_log = np.log(smoothed) - np.log(smoothed.sum(axis=1).reshape(-1, 1))
    prior_log = np.log(class_count) - np.log(class_count.sum())
    joint = x @ word_log.T + prior_log
    return np.exp(joint - np.atleast_2d(logsumexp(joint, axis=1)).T)


def poly_case(dataset, seed, steps):
    """Regression: the moons inputs of the other models with a degree-2 target plus noise at
    256/2048/8192 rows, or the diabetes data as "real". Same 75/25 split (not stratified: the
    target is a number). Inputs and target are standardized on the training rows."""
    rng = np.random.default_rng(seed)
    if dataset == "real":
        x, target = load_diabetes(return_X_y=True)
    else:
        rows = int(dataset)
        moons, _ = make_moons(n_samples=rows, noise=0.18, random_state=seed)
        x = np.column_stack((moons, rng.normal(size=(rows, 6))))
        target = (x[:, 0] * x[:, 1] + 0.5 * x[:, 2] ** 2 - x[:, 3] + x[:, 4] * x[:, 5]
                  + rng.normal(scale=0.3, size=rows))
    x, xt, target, yt = train_test_split(x, target, test_size=0.25, random_state=seed)
    scaler = StandardScaler().fit(x)
    x, xt = scaler.transform(x), scaler.transform(xt)
    mean, scale = target.mean(), target.std()
    target, yt = (target - mean) / scale, (yt - mean) / scale
    d = x.shape[1]
    width = d + d * (d + 1) // 2
    args = (x, target[:, None], np.zeros((width, 1)), steps, 0.02)
    return args, xt, yt


def als_case(dataset, seed, steps):
    """Ratings: synthetic users x 40 items of rank 4 plus noise at 256/2048/8192 users, or the
    digits images (1,797 x 64 pixel values) as "real". 60% of the entries are observed; 25% of
    the observed entries are held out for the test, 75% train (the 75/25 split, over entries)."""
    rng = np.random.default_rng(seed)
    if dataset == "real":
        ratings = load_digits(return_X_y=True)[0] / 16.0
    else:
        rows = int(dataset)
        ratings = (rng.normal(size=(rows, 4)) @ rng.normal(size=(40, 4)).T / 2.0
                   + rng.normal(scale=0.1, size=(rows, 40)))
    draw = rng.random(ratings.shape)
    mask = (draw < 0.45).astype(float)
    held = np.nonzero((draw >= 0.45) & (draw < 0.6))
    items = rng.normal(0, 0.5, size=(ratings.shape[1], 4))
    args = (ratings * mask, mask, items, steps, 0.1)
    return args, np.stack(held), ratings[held]


def hmm_log_likelihoods(state, obs):
    """Log-probability of each sequence, by the forward pass in the log domain (an independent
    route: no scaling, one sequence at a time)."""
    start, trans, emit = (np.log(a) for a in state)
    current = start + emit[:, obs[:, 0]].T
    for t in range(1, obs.shape[1]):
        current = logsumexp(current[:, :, None] + trans, axis=1) + emit[:, obs[:, t]].T
    return logsumexp(current, axis=1)


def hmm_case(dataset, seed, steps):
    """Symbol sequences: drawn from a 3-state, 6-symbol HMM (length 20) at 256/2048/8192
    sequences, or the digits images as "real": each image is a sequence of its 64 pixels,
    with the brightness cut into 4 levels. 75/25 split over sequences; the test score is the
    log-probability of the held-out sequences."""
    rng = np.random.default_rng(seed)
    if dataset == "real":
        obs = (load_digits(return_X_y=True)[0] // 4.25).astype(np.int64)
        symbols = 4
    else:
        count, length, symbols = int(dataset), 20, 6
        true_trans = 0.7 * np.eye(3) + 0.3 * rng.dirichlet(np.ones(3), size=3)
        true_emit = rng.dirichlet(0.5 * np.ones(symbols), size=3)
        states = np.empty((count, length), dtype=np.int64)
        states[:, 0] = rng.choice(3, size=count)
        for t in range(1, length):
            draws = rng.random(count)[:, None]
            states[:, t] = (draws > np.cumsum(true_trans[states[:, t - 1]], axis=1)).sum(axis=1).clip(max=2)
        draws = rng.random((count, length))[:, :, None]
        obs = (draws > np.cumsum(true_emit[states], axis=2)).sum(axis=2).clip(max=symbols - 1)
    obs, held = train_test_split(obs, test_size=0.25, random_state=seed)
    args = (obs, np.full(3, 1 / 3), rng.dirichlet(5 * np.ones(3), size=3),
            rng.dirichlet(5 * np.ones(symbols), size=3), steps)
    return args, held, np.zeros(len(held))


def lora_forward(state, tokens, frozen):
    """Predicted probability per sequence, written independently of lora.py (loops over
    sequences, effective weights built once)."""
    query_up, query_down, value_up, value_down = state
    frozen_query, frozen_key, frozen_value, head = frozen
    wq, wv = frozen_query + query_up @ query_down, frozen_value + value_up @ value_down
    out = np.empty(len(tokens))
    for n, sequence in enumerate(tokens):
        scores = (sequence @ wq) @ (sequence @ frozen_key).T / np.sqrt(sequence.shape[1])
        attention = np.exp(scores - logsumexp(scores, axis=1, keepdims=True))
        out[n] = expit(((attention @ (sequence @ wv)).mean(axis=0) @ head).item())
    return out


def lora_case(dataset, seed, steps):
    """Sequences of 8 vectors of size 8: random tokens labelled by a hidden "teacher" (the
    frozen layer plus its own rank-2 adapters) at 256/2048/8192 sequences, or the digits images
    as "real" (each image is a sequence of its 8 pixel rows; label: digit 5 or above).
    The frozen weights are random, standing in for a pretrained layer. Rank-2 adapters."""
    rng = np.random.default_rng(seed)
    d, rank = 8, 2
    frozen = tuple(rng.normal(0, 1 / np.sqrt(d), size=(d, d)) for _ in range(3)) + (rng.normal(size=(d, 1)),)
    if dataset == "real":
        x, digits = load_digits(return_X_y=True)
        labels = (digits >= 5).astype(int)
    else:
        x = rng.normal(size=(int(dataset), 8 * d))
        teacher = tuple(rng.normal(0, 0.8, size=shape) for shape in ((d, rank), (rank, d)) * 2)
        chance = lora_forward(teacher, x.reshape(-1, 8, d), frozen)
        labels = (chance > np.median(chance)).astype(int)
    x, xt, labels, yt = train_test_split(x, labels, test_size=0.25, stratify=labels,
                                          random_state=seed)
    scaler = StandardScaler().fit(x)
    x, xt = scaler.transform(x).reshape(-1, 8, d), scaler.transform(xt).reshape(-1, 8, d)
    down = [rng.normal(0, 1 / np.sqrt(d), size=(rank, d)) for _ in range(2)]
    args = (x, labels[:, None].astype(float), *frozen, *down, steps, 2.0)
    return args, (xt, *frozen), yt


def dqn_world(kind, obs, action):
    """One move of the control problem, written from the textbook equations with plain floats
    (independent of dqn.py): (next observation, reward, ended)."""
    if kind == 0:
        x, x_dot, theta, theta_dot = (float(v) for v in obs)
        force = 10.0 * (2 * action - 1)
        total_mass, pole_mass_length = 1.0 + 0.1, 0.1 * 0.5
        temp = (force + pole_mass_length * theta_dot ** 2 * math.sin(theta)) / total_mass
        theta_acc = (9.8 * math.sin(theta) - math.cos(theta) * temp) / (
            0.5 * (4.0 / 3.0 - 0.1 * math.cos(theta) ** 2 / total_mass))
        x_acc = temp - pole_mass_length * theta_acc * math.cos(theta) / total_mass
        new = [x + 0.02 * x_dot, x_dot + 0.02 * x_acc, theta + 0.02 * theta_dot, theta_dot + 0.02 * theta_acc]
        return new, 1.0, abs(new[0]) > 2.4 or abs(new[2]) > 12 * 2 * math.pi / 360
    position, velocity = float(obs[0]), float(obs[1])
    velocity = min(0.07, max(-0.07, velocity + (action - 1) * 0.001 + math.cos(3 * position) * -0.0025))
    position = min(0.6, max(-1.2, position + velocity))
    if position <= -1.2:
        velocity = 0.0
    return [position, velocity, 0.0, 0.0], -1.0, position >= 0.5


def dqn_start(kind, noise):
    return list(noise * 0.1 - 0.05) if kind == 0 else [-0.6 + 0.2 * noise[0], 0.0, 0.0, 0.0]


def dqn_greedy_returns(state, world):
    """Total reward of 5 test episodes (fixed starts) acting greedily with the trained network."""
    w1, b1, w2, b2 = state[:4]
    kind, seed = int(world[0]), int(world[1])
    totals = []
    for episode in range(5):
        obs = dqn_start(kind, np.random.default_rng([seed, 1 << 29, episode]).random(4))
        total = 0.0
        for _ in range(200):
            action = int(np.argmax(np.maximum(np.asarray(obs) @ w1 + b1, 0.0) @ w2 + b2))
            obs, reward, ended = dqn_world(kind, obs, action)
            total += reward
            if ended:
                break
        totals.append(total)
    return np.array(totals)


def dqn_reference(args):
    """The whole training run again, one record at a time, independent of dqn.py."""
    world, w1, w2, capacity, steps, rate = args
    kind, seed, discount, sync, batch = int(world[0]), int(world[1]), world[2], int(world[3]), int(world[4])
    w1, w2 = w1.copy(), w2.copy()
    b1, b2 = np.zeros(w1.shape[1]), np.zeros(w2.shape[1])
    target = [w1.copy(), b1.copy(), w2.copy(), b2.copy()]
    memory = np.zeros((capacity, 11))
    obs, moves, episodes = dqn_start(kind, np.random.default_rng([seed, 1 << 30]).random(4)), 0, 0
    for step in range(steps):
        u = np.random.default_rng([seed, step]).random(6 + batch)
        if u[0] < max(0.05, 1.0 - step / 200.0):
            action = int(u[1] * w2.shape[1])
        else:
            action = int(np.argmax(np.maximum(np.asarray(obs) @ w1 + b1, 0.0) @ w2 + b2))
        new, reward, ended = dqn_world(kind, obs, action)
        memory[step % capacity] = [*obs, action, reward, *new, float(ended)]
        if ended or moves + 1 >= 200:
            obs, moves, episodes = dqn_start(kind, u[2:6]), 0, episodes + 1
        else:
            obs, moves = new, moves + 1
        g_w1, g_b1, g_w2, g_b2 = (np.zeros_like(a) for a in (w1, b1, w2, b2))
        for index in (u[6:] * min(step + 1, capacity)).astype(int):
            row = memory[index]
            taken = int(row[4])
            hidden = np.maximum(row[:4] @ w1 + b1, 0.0)
            best = np.max(np.maximum(row[6:10] @ target[0] + target[1], 0.0) @ target[2] + target[3])
            delta = ((hidden @ w2 + b2)[taken] - (row[5] + discount * (1.0 - row[10]) * best)) / batch
            g_w2[:, taken] += hidden * delta
            g_b2[taken] += delta
            back = w2[:, taken] * delta * (hidden > 0)
            g_w1 += np.outer(row[:4], back)
            g_b1 += back
        w1, b1, w2, b2 = w1 - rate * g_w1, b1 - rate * g_b1, w2 - rate * g_w2, b2 - rate * g_b2
        if (step + 1) % sync == 0:
            target = [w1.copy(), b1.copy(), w2.copy(), b2.copy()]
    return (w1, b1, w2, b2, *target, memory, np.array([*obs, float(moves)])), episodes


def dqn_case(dataset, seed, steps):
    """Reinforcement learning has no dataset. The three sizes 256/2048/8192 are the capacity of
    the replay memory on CartPole; "real" is a second standard problem, MountainCar, with a
    memory of 2048. Hidden layer of 16 units, batch 32, discount 0.99, target copied every 25."""
    rng = np.random.default_rng(seed)
    kind = 1 if dataset == "real" else 0
    capacity = 2048 if dataset == "real" else int(dataset)
    world = np.array([kind, seed, 0.99, 25, 32], dtype=float)
    w1 = rng.normal(0, 0.5, size=(4, 16))
    w2 = rng.normal(0, 0.25, size=(16, 3 if kind else 2))
    return (world, w1, w2, capacity, steps, 0.05), world, np.zeros(5)


def make_case(model, dataset, seed, steps):
    if model == "dqn":
        return dqn_case(dataset, seed, steps)
    if model == "lora":
        return lora_case(dataset, seed, steps)
    if model == "hmm":
        return hmm_case(dataset, seed, steps)
    if model == "als":
        return als_case(dataset, seed, steps)
    if model == "bayes":
        return bayes_case(dataset, seed, steps)
    if model == "poly":
        return poly_case(dataset, seed, steps)
    rng = np.random.default_rng(seed)
    if dataset == "real":
        loader = load_iris if model == "gmm" else load_breast_cancer
        x, labels = loader(return_X_y=True)
    elif model == "gmm":
        rows = int(dataset)
        centers = np.zeros((3, 8))
        centers[1, :3] = 3
        centers[2, :3] = -3
        labels = rng.choice(3, size=rows, p=[0.25, 0.45, 0.30])
        x = centers[labels] + rng.normal(size=(rows, 8))
    else:
        rows = int(dataset)
        moons, labels = make_moons(n_samples=rows, noise=0.18, random_state=seed)
        x = np.column_stack((moons, rng.normal(size=(rows, 6))))
    x, xt, labels, yt = train_test_split(x, labels, test_size=0.25, stratify=labels,
                                          random_state=seed)
    scaler = StandardScaler().fit(x)
    x, xt = scaler.transform(x), scaler.transform(xt)
    if model in ("tree", "tree_routed"):
        # sklearn Splitter.init draws its xorshift seed this way; features start in order.
        d = x.shape[1]
        splitter = np.concatenate((np.arange(d), np.zeros(d),
                                   [np.random.RandomState(seed).randint(0, 2147483647)])).astype(float)
        args = (x, labels, splitter, steps, 6)
    elif model == "forest":
        seeds = np.random.RandomState(seed).randint(np.iinfo(np.int32).max, size=steps)
        args = (x, labels, seeds, steps, 6)
    elif model == "logistic":
        w = rng.normal(0, 1 / np.sqrt(x.shape[1]), size=(x.shape[1], 1))
        args = (x, labels[:, None].astype(float), w, steps, 0.35)
    elif model == "gmm":
        # Three means at quantiles of the first feature; no label-dependent initialization.
        order = np.argsort(x[:, 0])
        means = x[order[(np.array([0.12, 0.5, 0.88]) * len(x)).astype(int)]].copy()
        args = (x, np.full(3, 1 / 3), means, np.ones_like(means), steps)
    else:
        hidden = 16
        w1 = rng.normal(0, 1 / np.sqrt(x.shape[1]), size=(x.shape[1], hidden))
        w2 = rng.normal(0, 1 / np.sqrt(hidden), size=(hidden, 1))
        args = (x, labels[:, None].astype(float), w1, w2, steps, 0.35)
    return args, xt, yt


def probabilities(model, state, x):
    if model == "bayes":
        return bayes_probabilities(state, x)
    if model == "dqn":
        return dqn_greedy_returns(state, x)
    if model == "lora":
        return lora_forward(state, x[0], x[1:])
    if model == "hmm":
        return hmm_log_likelihoods(state, x)
    if model == "als":
        return np.sum(state[0][x[0]] * state[1][x[1]], axis=1)
    if model == "logistic":
        return expit(x @ state[0] + state[1]).ravel()
    if model == "poly":
        first, second = np.triu_indices(x.shape[1])
        return (np.column_stack((x, x[:, first] * x[:, second])) @ state[0] + state[1]).ravel()
    if model == "mlp":
        w1, w2, b1, b2 = state
        return expit(np.tanh(x @ w1 + b1) @ w2 + b2).ravel()
    if model == "gmm":
        w, mu, var = state
        joint = np.stack([np.log(p) - 0.5 * np.sum(np.log(2*np.pi*v) + (x-m)**2/v, axis=1)
                          for p, m, v in zip(w, mu, var)], axis=1)
        return np.exp(joint - np.logaddexp.reduce(joint, axis=1, keepdims=True))
    predictions = []
    # Match sklearn's float32 routing at prediction time.
    values = x.astype(np.float32)
    for tree in state:
        nodes = np.zeros(len(x), dtype=int)
        active = tree[nodes, 0] >= 0
        while active.any():
            idx = nodes[active]
            left = values[active, tree[idx, 2].astype(int)] <= tree[idx, 3]
            nodes[active] = np.where(left, tree[idx, 0], tree[idx, 1]).astype(int)
            active = tree[nodes, 0] >= 0
        predictions.append(tree[nodes, 4])
    return np.mean(predictions, axis=0)


def numerical_gradients(x, y, state):
    def loss():
        a, b, c, d = state
        logits = np.tanh(x @ a + c) @ b + d
        return np.mean(np.logaddexp(0.0, logits) - y * logits)

    gradients = []
    for matrix in state:
        gradient = np.empty_like(matrix)
        for index in np.ndindex(matrix.shape):
            old = matrix[index]
            matrix[index] = old + 1e-5
            plus = loss()
            matrix[index] = old - 1e-5
            minus = loss()
            matrix[index] = old
            gradient[index] = (plus-minus)/2e-5
        gradients.append(gradient)
    return gradients


def check_mlp_gradients(run, args):
    x, y, w1, w2, _, rate = args
    x, y = x[:16], y[:16]
    start = (w1.copy(), w2.copy(), np.zeros(w1.shape[1]), np.zeros(1))
    after = run(x, y, w1, w2, 1, rate)
    finite = numerical_gradients(x, y, start)
    first_error = max(np.max(np.abs((before-updated)/rate - grad))
                      for before, updated, grad in zip(start, after, finite))
    assert first_error < 1e-7
    # Independently train using only numerical derivatives, including nonzero biases.
    state = start
    for _ in range(4):
        grads = numerical_gradients(x, y, state)
        state = tuple(a-rate*g for a, g in zip(state, grads))
    actual = run(x, y, w1, w2, 4, rate)
    trajectory_error = max(np.max(np.abs(a-b)) for a, b in zip(state, actual))
    assert trajectory_error < 1e-7
    return float(first_error), float(trajectory_error)


def check_linear_gradients(model, run, args):
    """As check_mlp_gradients: the first update and a 4-update run must match updates made
    from numerical derivatives of the loss only."""
    x, y, w, _, rate = args
    x, y = x[:16], y[:16]
    if model == "poly":
        first, second = np.triu_indices(x.shape[1])
        inputs = np.column_stack((x, x[:, first] * x[:, second]))
    else:
        inputs = x

    def gradients(state):
        def loss():
            out = inputs @ state[0] + state[1]
            if model == "poly":
                return 0.5 * np.mean((out - y) ** 2)
            return np.mean(np.logaddexp(0.0, out) - y * out)
        result = []
        for matrix in state:
            gradient = np.empty_like(matrix)
            for index in np.ndindex(matrix.shape):
                old = matrix[index]
                matrix[index] = old + 1e-5
                plus = loss()
                matrix[index] = old - 1e-5
                minus = loss()
                matrix[index] = old
                gradient[index] = (plus - minus) / 2e-5
            result.append(gradient)
        return result

    start = (w.copy(), np.zeros(1))
    after = run(x, y, w, 1, rate)
    first_error = max(np.max(np.abs((before - updated) / rate - grad))
                      for before, updated, grad in zip(start, after, gradients(start)))
    assert first_error < 1e-7
    state = start
    for _ in range(4):
        state = tuple(a - rate * g for a, g in zip(state, gradients(state)))
    trajectory_error = max(np.max(np.abs(a - b)) for a, b in zip(state, run(x, y, w, 4, rate)))
    assert trajectory_error < 1e-7
    return float(first_error), float(trajectory_error)


def quality(model, run, args, xt, yt, seed):
    state = run(*args)
    pred = probabilities(model, state, xt)
    if model == "dqn":
        ref, episodes = dqn_reference(args)
        for ours, theirs in zip(state, ref):
            np.testing.assert_allclose(ours, theirs, rtol=1e-9, atol=1e-11)
        return {"greedy_return_mean_of_5": float(pred.mean()), "training_episodes_finished": episodes,
                "oracle_max_error": float(max(np.max(np.abs(a - b)) for a, b in zip(state, ref)))}
    if model == "lora":
        # As check_mlp_gradients: updates made from numerical derivatives of an independently
        # written loss must match the first update and a 4-update run.
        tokens, y, fq, fk, fv, head, qd, vd, steps, rate = args
        frozen = (fq, fk, fv, head)

        def loss_of(s, rows=slice(None)):
            p = lora_forward(s, tokens[rows], frozen)
            return log_loss(y.ravel()[rows], p, labels=[0, 1])

        def gradients(s):
            result = []
            for matrix in s:
                gradient = np.empty_like(matrix)
                for index in np.ndindex(matrix.shape):
                    old = matrix[index]
                    matrix[index] = old + 1e-5
                    plus = loss_of(s, slice(0, 16))
                    matrix[index] = old - 1e-5
                    minus = loss_of(s, slice(0, 16))
                    matrix[index] = old
                    gradient[index] = (plus - minus) / 2e-5
                result.append(gradient)
            return result

        small = (tokens[:16], y[:16], fq, fk, fv, head, qd, vd)
        current = (np.zeros((fq.shape[0], qd.shape[0])), qd.copy(), np.zeros((fv.shape[0], vd.shape[0])), vd.copy())
        first_error = max(np.max(np.abs((before - after) / rate - grad)) for before, after, grad
                          in zip(current, run(*small, 1, rate), gradients(current)))
        assert first_error < 1e-7
        for _ in range(4):
            current = tuple(a - rate * g for a, g in zip(current, gradients(current)))
        trajectory_error = max(np.max(np.abs(a - b)) for a, b in zip(current, run(*small, 4, rate)))
        assert trajectory_error < 1e-6
        initial = (np.zeros_like(state[0]), qd, np.zeros_like(state[2]), vd)
        assert loss_of(state) < loss_of(initial)
        return {"heldout_accuracy": accuracy_score(yt, pred >= 0.5), "heldout_log_loss": log_loss(yt, pred),
                "finite_difference_max_error": float(first_error), "four_step_max_error": float(trajectory_error),
                "train_loss_initial": loss_of(initial), "train_loss_final": loss_of(state)}
    if model == "hmm":
        # Independent reference: Baum-Welch in the log domain (no scaling).
        obs, start, trans, emit, steps = args
        count, length = obs.shape
        ref, likelihoods = (start, trans, emit), []
        for _ in range(steps):
            ls, lt, le = (np.log(a) for a in ref)
            shown = le[:, obs].transpose(1, 2, 0)
            la = np.empty((count, length, len(start)))
            lb = np.zeros((count, length, len(start)))
            la[:, 0] = ls + shown[:, 0]
            for t in range(1, length):
                la[:, t] = logsumexp(la[:, t - 1][:, :, None] + lt, axis=1) + shown[:, t]
            for t in range(length - 2, -1, -1):
                lb[:, t] = logsumexp(lt + (shown[:, t + 1] + lb[:, t + 1])[:, None, :], axis=2)
            evidence = logsumexp(la[:, -1], axis=1)
            likelihoods.append(float(evidence.sum()))
            gamma = np.exp(la + lb - evidence[:, None, None])
            new_trans = np.zeros_like(trans)
            for t in range(length - 1):
                new_trans += np.exp(la[:, t][:, :, None] + lt + (shown[:, t + 1] + lb[:, t + 1])[:, None, :]
                                    - evidence[:, None, None]).sum(axis=0)
            new_emit = np.stack([gamma[obs == symbol].sum(axis=0) for symbol in range(emit.shape[1])], axis=1)
            ref = (gamma[:, 0].sum(axis=0) / count, new_trans / new_trans.sum(axis=1, keepdims=True),
                   new_emit / new_emit.sum(axis=1, keepdims=True))
        for ours, theirs in zip(state, ref):
            np.testing.assert_allclose(ours, theirs, rtol=1e-7, atol=1e-9)
        # EM never lowers the likelihood of the training data.
        assert all(b >= a - 1e-7 * abs(a) for a, b in zip(likelihoods, likelihoods[1:]))
        return {"heldout_log_likelihood_per_symbol": float(pred.sum() / xt.size),
                "oracle_max_error": float(max(np.max(np.abs(a - b)) for a, b in zip(state, ref))),
                "train_log_likelihood_first": likelihoods[0],
                "train_log_likelihood_last": likelihoods[-1]}
    if model == "als":
        # Independent reference: one least-squares problem per row, solved by lstsq on the
        # observed entries with the ridge term added as extra rows.
        ratings, mask, items, steps, reg = args
        def solve(r, m, f):
            out = np.empty((len(r), f.shape[1]))
            for i in range(len(r)):
                seen = m[i] > 0
                a = np.vstack((f[seen], np.sqrt(reg) * np.eye(f.shape[1])))
                b = np.concatenate((r[i, seen], np.zeros(f.shape[1])))
                out[i] = np.linalg.lstsq(a, b, rcond=None)[0]
            return out
        ref_items, losses = items, []
        for _ in range(steps):
            ref_users = solve(ratings, mask, ref_items)
            ref_items = solve(ratings.T, mask.T, ref_users)
            losses.append(float(np.sum(mask * (ratings - ref_users @ ref_items.T) ** 2)
                                + reg * (np.sum(ref_users ** 2) + np.sum(ref_items ** 2))))
        np.testing.assert_allclose(state[0], ref_users, rtol=1e-7, atol=1e-8)
        np.testing.assert_allclose(state[1], ref_items, rtol=1e-7, atol=1e-8)
        assert all(b <= a * (1 + 1e-9) for a, b in zip(losses, losses[1:]))
        return {"heldout_rmse": float(np.sqrt(np.mean((pred - yt) ** 2))),
                "heldout_r2": r2_score(yt, pred),
                "oracle_max_error": float(max(np.max(np.abs(state[0] - ref_users)),
                                              np.max(np.abs(state[1] - ref_items)))),
                "train_objective_first": losses[0], "train_objective_last": losses[-1]}
    if model in ("logistic", "poly"):
        grad_error, trajectory_error = check_linear_gradients(model, run, args)
        x, y, w, _, _ = args
        initial = (w, np.zeros(1))
        if model == "poly":
            loss = lambda s: float(0.5 * np.mean((probabilities(model, s, x) - y.ravel()) ** 2))
            metrics = {"heldout_r2": r2_score(yt, pred),
                       "heldout_mse": float(np.mean((pred - yt) ** 2))}
        else:
            loss = lambda s: log_loss(y.ravel(), probabilities(model, s, x))
            metrics = {"heldout_accuracy": accuracy_score(yt, pred >= 0.5),
                       "heldout_log_loss": log_loss(yt, pred)}
        assert loss(state) < loss(initial)
        metrics.update(finite_difference_max_error=grad_error, four_step_max_error=trajectory_error,
                       train_loss_initial=loss(initial), train_loss_final=loss(state))
        return metrics
    if model == "bayes":
        # Same batches through scikit-learn's own partial_fit: counts and probabilities identical.
        x, y, feature_count, _, steps, size = args
        ref = MultinomialNB(alpha=1.0)
        for step in range(steps):
            if step * size < len(x):
                ref.partial_fit(x[step*size:(step+1)*size], y[step*size:(step+1)*size],
                                classes=np.arange(len(feature_count)))
        np.testing.assert_array_equal(state[0], ref.feature_count_)
        np.testing.assert_array_equal(state[1], ref.class_count_)
        np.testing.assert_array_equal(pred, ref.predict_proba(xt))
        return {"heldout_accuracy": accuracy_score(yt, pred.argmax(axis=1)),
                "heldout_log_loss": log_loss(yt, pred, labels=np.arange(len(feature_count)))}
    if model == "gmm":
        x, weights, means, var, steps = args
        ref = GaussianMixture(3, covariance_type="diag", max_iter=steps, tol=0,
                              weights_init=weights, means_init=means, precisions_init=1/var,
                              reg_covar=1e-6, random_state=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            ref.fit(x)
        for ours, theirs in zip(state, (ref.weights_, ref.means_, ref.covariances_)):
            np.testing.assert_allclose(ours, theirs, rtol=1e-7, atol=1e-8)
        np.testing.assert_allclose(pred, ref.predict_proba(xt), atol=1e-7, rtol=0)
        return {"heldout_ARI": adjusted_rand_score(yt, pred.argmax(axis=1)),
                "oracle_max_probability_error": float(np.max(np.abs(pred-ref.predict_proba(xt))))}
    labels = (pred > 0.5) if model in ("forest", "tree", "tree_routed") else (pred >= 0.5)
    metrics = {"heldout_accuracy": accuracy_score(yt, labels), "heldout_log_loss": log_loss(yt, pred)}
    if model == "forest":
        x, y, _, steps, depth = args
        ref = RandomForestClassifier(n_estimators=steps, max_depth=depth, max_features="sqrt",
                                     n_jobs=1, random_state=seed).fit(x, y)
        np.testing.assert_allclose(pred, ref.predict_proba(xt)[:, 1], atol=1e-14, rtol=0)
        np.testing.assert_array_equal(labels, ref.predict(xt))
    elif model in ("tree", "tree_routed"):
        # The whole node table must equal scikit-learn's own tree, bit for bit.
        x, y, _, steps, depth = args
        ref = DecisionTreeClassifier(max_depth=depth, random_state=seed).fit(x, y)
        t = ref.tree_
        table, k, inner = state[0], t.node_count, t.children_left >= 0
        assert int((table[:, 4] >= 0).sum()) == k <= steps
        np.testing.assert_array_equal(table[:k, 0], t.children_left)
        np.testing.assert_array_equal(table[:k, 1], t.children_right)
        np.testing.assert_array_equal(table[:k, 2][inner], t.feature[inner])
        np.testing.assert_array_equal(table[:k, 3][inner], t.threshold[inner])
        np.testing.assert_array_equal(table[:k, 4], t.value[:, 0, 1])
        np.testing.assert_array_equal(pred, ref.predict_proba(xt)[:, 1])
        np.testing.assert_array_equal(labels, ref.predict(xt))
        metrics.update(nodes=k)
    else:
        grad_error, trajectory_error = check_mlp_gradients(run, args)
        metrics.update(finite_difference_max_error=grad_error, four_step_max_error=trajectory_error)
        _, y, w1, w2, _, _ = args
        initial = (w1, w2, np.zeros(w1.shape[1]), np.zeros(1))
        train_initial = log_loss(y.ravel(), probabilities(model, initial, args[0]))
        train_final = log_loss(y.ravel(), probabilities(model, state, args[0]))
        assert train_final < train_initial
        metrics.update(train_loss_initial=train_initial, train_loss_final=train_final)
    return metrics
