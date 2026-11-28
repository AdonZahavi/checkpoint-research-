"""Deterministic data preparation, training arguments, and independent model checks."""
import warnings

import numpy as np
from scipy.special import expit
from sklearn.datasets import load_breast_cancer, load_iris, make_moons
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, adjusted_rand_score, log_loss
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def make_case(model, dataset, seed, steps):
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
    if model == "forest":
        seeds = np.random.RandomState(seed).randint(np.iinfo(np.int32).max, size=steps)
        args = (x, labels, seeds, steps, 6)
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


def quality(model, run, args, xt, yt, seed):
    state = run(*args)
    pred = probabilities(model, state, xt)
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
    labels = (pred > 0.5) if model == "forest" else (pred >= 0.5)
    metrics = {"heldout_accuracy": accuracy_score(yt, labels), "heldout_log_loss": log_loss(yt, pred)}
    if model == "forest":
        x, y, _, steps, depth = args
        ref = RandomForestClassifier(n_estimators=steps, max_depth=depth, max_features="sqrt",
                                     n_jobs=1, random_state=seed).fit(x, y)
        np.testing.assert_allclose(pred, ref.predict_proba(xt)[:, 1], atol=1e-14, rtol=0)
        np.testing.assert_array_equal(labels, ref.predict(xt))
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
