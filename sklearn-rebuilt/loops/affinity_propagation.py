import numpy as np
from sklearn.cluster import _affinity_propagation as original


def new(f):
    return f


@new
def part(parts: tuple, index: int) -> np.ndarray:
    return parts[index]


INF: float = float("inf")


@new
def without_degeneracies(S: np.ndarray, noise: np.ndarray) -> np.ndarray:
    return S + (np.finfo(S.dtype).eps * S + np.finfo(S.dtype).tiny * 100) * noise


@new
def with_diagonal(a: np.ndarray, values: np.ndarray) -> np.ndarray:
    a.flat[:: a.shape[0] + 1] = values
    return a


@new
def diagonal(a: np.ndarray) -> np.ndarray:
    return np.diag(a).copy()


@new
def largest_places(a: np.ndarray) -> np.ndarray:
    return np.argmax(a, axis=1)


@new
def largest(a: np.ndarray) -> np.ndarray:
    return np.max(a, axis=1)


@new
def take(a: np.ndarray, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
    return a[rows, columns]


@new
def as_column(a: np.ndarray) -> np.ndarray:
    return a[:, None]


@new
def positive_part(a: np.ndarray) -> np.ndarray:
    return np.maximum(a, 0)


def remainder(a: int, b: int) -> int:
    return a % b


def count(a: np.ndarray) -> int:
    return np.sum(a, axis=0)


def still_moving(se: np.ndarray, convergence_iter: int, n_samples: int) -> bool:
    return np.sum((se == convergence_iter) + (se == 0)) != n_samples


@new
def exemplars(S: np.ndarray, E: np.ndarray, never_converged: int) -> tuple:
    """The original lines after the loop."""
    n_samples = S.shape[0]
    I = np.flatnonzero(E)
    K = I.size
    if K > 0:
        if never_converged:
            original.warnings.warn("did not converge", original.ConvergenceWarning)
        c = np.argmax(S[:, I], axis=1)
        c[I] = np.arange(K)
        for k in range(K):
            ii = np.where(c == k)[0]
            j = np.argmax(np.sum(S[ii[:, np.newaxis], ii], axis=0))
            I[k] = ii[j]
        c = np.argmax(S[:, I], axis=1)
        c[I] = np.arange(K)
        labels = I[c]
        cluster_centers_indices = np.unique(labels)
        labels = np.searchsorted(cluster_centers_indices, labels)
    else:
        original.warnings.warn("did not converge", original.ConvergenceWarning)
        labels = np.array([-1] * n_samples)
        cluster_centers_indices = []
    return cluster_centers_indices, labels


def _affinity_propagation(
    S: np.ndarray, noise: np.ndarray, preference: np.ndarray, convergence_iter: int, max_iter: int, damping: float
) -> tuple:
    """Main affinity propagation algorithm. The random numbers added to S are an argument here."""
    n_samples = S.shape[0]
    S = without_degeneracies(with_diagonal(S, preference), noise)
    A = np.zeros((n_samples, n_samples))
    R = np.zeros((n_samples, n_samples))
    e = np.zeros((n_samples, convergence_iter))
    ind = np.arange(0, n_samples, 1)
    keep = 1.0 - damping

    for it in range(max_iter):  # type: int
        # compute responsibilities
        tmp = A + S
        I = largest_places(tmp)
        Y = take(tmp, ind, I)
        tmp[ind, I] = -INF
        Y2 = largest(tmp)
        tmp = S - as_column(Y)
        tmp[ind, I] = take(S, ind, I) - Y2

        # Damping
        tmp = keep * tmp
        R = damping * R + tmp

        # compute availabilities
        tmp = with_diagonal(positive_part(R), diagonal(R))
        tmp = tmp - tmp.sum(0)
        dA = diagonal(tmp)
        tmp = with_diagonal(positive_part(tmp), dA)

        # Damping
        tmp = keep * tmp
        A = damping * A - tmp

        # Check for convergence
        E = (diagonal(A) + diagonal(R)) > 0
        e[:, remainder(it, convergence_iter)] = E
        K = count(E)

        if not it < convergence_iter:
            unconverged = still_moving(e.sum(1), convergence_iter, n_samples)
            if (not unconverged and K > 0) or it == max_iter:
                never_converged = False
                break
    else:
        never_converged = True

    found = exemplars(S, E, never_converged)
    return part(found, 0), part(found, 1), it + 1
