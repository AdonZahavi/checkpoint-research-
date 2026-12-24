from checkpoint import persist

"A hidden Markov model with discrete observations, trained by Baum-Welch (EM): each update\nruns the scaled forward and backward passes over every sequence, then re-estimates the start,\ntransition and emission probabilities from the expected counts.\n\nState carried between updates: the three probability tables.\n"
import numpy as np
from effects import new


@new
def forward(
    obs: np.ndarray, start: np.ndarray, trans: np.ndarray, emit: np.ndarray
) -> np.ndarray:
    """Scaled forward pass. Result [sequence, time, state + 1]: the normalized forward
    probabilities, and in the last column the scale (the probability of this observation given
    the earlier ones)."""
    count, length = obs.shape
    out = np.empty((count, length, len(start) + 1))
    current = start * emit[:, obs[:, 0]].T
    for t in range(length):
        if t > 0:
            current = np.dot(out[:, t - 1, :-1], trans) * emit[:, obs[:, t]].T
        scale = current.sum(axis=1)
        out[:, t, :-1] = current / scale[:, None]
        out[:, t, -1] = scale
    return out


@new
def backward(
    obs: np.ndarray, trans: np.ndarray, emit: np.ndarray, alphas: np.ndarray
) -> np.ndarray:
    """Scaled backward pass, using the scales of the forward pass. Result [sequence, time, state]."""
    count, length = obs.shape
    out = np.ones((count, length, len(trans)))
    for t in range(length - 2, -1, -1):
        later = emit[:, obs[:, t + 1]].T * out[:, t + 1]
        out[:, t] = np.dot(later, trans.T) / alphas[:, t + 1, -1][:, None]
    return out


@new
def state_posteriors(alphas: np.ndarray, betas: np.ndarray) -> np.ndarray:
    """Probability of each state at each time given the whole sequence."""
    return alphas[:, :, :-1] * betas


@new
def transition_counts(
    obs: np.ndarray,
    trans: np.ndarray,
    emit: np.ndarray,
    alphas: np.ndarray,
    betas: np.ndarray,
) -> np.ndarray:
    """Expected number of moves from each state to each state, over all sequences."""
    later = (
        emit[:, obs[:, 1:]].transpose(1, 2, 0)
        * betas[:, 1:]
        / alphas[:, 1:, -1][:, :, None]
    )
    return trans * np.einsum("nti,ntj->ij", alphas[:, :-1, :-1], later)


@new
def start_estimate(gamma: np.ndarray) -> np.ndarray:
    return gamma[:, 0].mean(axis=0)


@new
def row_normalized(counts: np.ndarray) -> np.ndarray:
    return counts / counts.sum(axis=1, keepdims=True)


@new
def emission_estimate(
    obs: np.ndarray, gamma: np.ndarray, emit: np.ndarray
) -> np.ndarray:
    """Expected number of times each state shows each symbol, normalized per state."""
    counts = np.zeros(emit.shape)
    for symbol in range(emit.shape[1]):
        counts[:, symbol] = (gamma * (obs == symbol)[:, :, None]).sum(axis=(0, 1))
    return counts / counts.sum(axis=1, keepdims=True)


def run(
    obs: np.ndarray,
    initial_start: np.ndarray,
    initial_trans: np.ndarray,
    initial_emit: np.ndarray,
    steps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`steps` Baum-Welch updates on all sequences."""
    [alphas, betas, counts, emit, gamma, start, step, trans] = (None,) * 8
    start = initial_start
    trans = initial_trans
    emit = initial_emit
    with persist.Loader(__file__, locals()) as transaction:
        if transaction:
            [alphas, betas, counts, emit, gamma, start, step, trans] = (
                transaction.move()
            )
        for step in transaction.iterate(range(steps)):  # type: int
            alphas = forward(obs, start, trans, emit)
            betas = backward(obs, trans, emit, alphas)
            gamma = state_posteriors(alphas, betas)
            counts = transition_counts(obs, trans, emit, alphas, betas)
            start = start_estimate(gamma)
            trans = row_normalized(counts)
            emit = emission_estimate(obs, gamma, emit)
            transaction.commit(alphas, betas, counts, emit, gamma, start, step, trans)
    return (start, trans, emit)
