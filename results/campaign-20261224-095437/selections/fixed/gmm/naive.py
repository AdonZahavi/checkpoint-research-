from checkpoint import persist
import numpy as np
from scipy.special import logsumexp
from effects import new


@new
def responsibilities(
    x: np.ndarray, weights: np.ndarray, means: np.ndarray, variances: np.ndarray
) -> np.ndarray:
    """E-step for a diagonal Gaussian mixture, normalized in log space."""
    differences = x[:, None, :] - means
    log_density = -0.5 * (
        np.log(2 * np.pi * variances) + differences**2 / variances
    ).sum(axis=2)
    joint = np.log(weights) + log_density
    return np.exp(joint - logsumexp(joint, axis=1, keepdims=True))


@new
def diagonal_variances(
    x: np.ndarray, posterior: np.ndarray, means: np.ndarray, counts: np.ndarray
) -> np.ndarray:
    """Centered weighted variance with diagonal regularization."""
    differences = x[:, None, :] - means
    return np.einsum("nk,nkd->kd", posterior, differences**2) / counts[:, None] + 1e-06


def run(
    x: np.ndarray,
    initial_weights: np.ndarray,
    initial_means: np.ndarray,
    initial_variances: np.ndarray,
    steps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Alternate expectation and maximization for a fixed number of EM updates."""
    [counts, means, posterior, step, variances, weights] = (None,) * 6
    weights = initial_weights
    means = initial_means
    variances = initial_variances
    with persist.Loader(__file__, locals()) as transaction:
        if transaction:
            [counts, means, posterior, step, variances, weights] = transaction.move()
        for step in transaction.iterate(range(steps)):  # type: int
            posterior = responsibilities(x, weights, means, variances)
            counts = 2.22e-15 + posterior.sum(axis=0)
            weights = counts / counts.sum()
            means = np.dot(posterior.T, x) / counts.reshape(-1, 1)
            variances = diagonal_variances(x, posterior, means, counts)
            transaction.commit(counts, means, posterior, step, variances, weights)
    return (weights, means, variances)
