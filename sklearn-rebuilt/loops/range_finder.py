import numpy as np
from scipy import linalg


def new(f):
    return f


@new
def part(parts: tuple, index: int) -> np.ndarray:
    return parts[index]


@new
def random_start(A: np.ndarray, size: int, state: tuple) -> np.ndarray:
    # The original lines for NumPy input. The array API branches are left out.
    random_state = np.random.RandomState()
    random_state.set_state(state)
    Q = np.asarray(random_state.normal(size=(A.shape[1], size)))
    if hasattr(A, "dtype") and np.issubdtype(A.dtype, np.floating):
        Q = Q.astype(A.dtype, copy=False)
    return Q


@new
def qr_normalizer(x: np.ndarray) -> tuple:
    return linalg.qr(x, mode="economic", check_finite=False)


@new
def normalizer(kind: str, x: np.ndarray) -> tuple:
    if kind == "QR":
        return qr_normalizer(x)
    if kind == "LU":
        return linalg.lu(x, permute_l=True, check_finite=False)
    return x, None


def randomized_range_finder(
    A: np.ndarray, size: int, n_iter: int, power_iteration_normalizer: str, state: tuple
) -> np.ndarray:
    """Compute an orthonormal matrix whose range approximates the range of A."""
    Q = random_start(A, size, state)

    # Deal with "auto" mode
    if power_iteration_normalizer == "auto":
        if n_iter <= 2:
            power_iteration_normalizer = "none"
        else:
            power_iteration_normalizer = "LU"

    # Perform power iterations with Q to further 'imprint' the top
    # singular vectors of A in Q
    for _ in range(n_iter):  # type: int
        both = normalizer(power_iteration_normalizer, A @ Q)
        Q = part(both, 0)
        _ = part(both, 1)
        both = normalizer(power_iteration_normalizer, A.T @ Q)
        Q = part(both, 0)
        _ = part(both, 1)

    # Sample the range of A using by linear projection of Q
    # Extract an orthonormal basis
    both = qr_normalizer(A @ Q)
    Q = part(both, 0)

    return Q
