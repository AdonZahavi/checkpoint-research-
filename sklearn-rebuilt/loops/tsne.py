import numpy as np
from sklearn.manifold import _t_sne


def new(f):
    return f


@new
def part(parts: tuple, index: int) -> np.ndarray:
    return parts[index]


def number(parts: tuple, index: int) -> float:
    return parts[index]


@new
def objective(kind: str, p: np.ndarray, args: tuple, options: tuple, compute_error: bool) -> tuple:
    return getattr(_t_sne, kind)(p, *args, **dict(options), compute_error=compute_error)


@new
def flat_copy(a: np.ndarray) -> np.ndarray:
    return a.copy().ravel()


@new
def zeros_like(a: np.ndarray) -> np.ndarray:
    return np.zeros_like(a)


@new
def ones_like(a: np.ndarray) -> np.ndarray:
    return np.ones_like(a)


# The original changes `gains` in place through two masks.
@new
def adjusted(gains: np.ndarray, update: np.ndarray, grad: np.ndarray, min_gain: float) -> np.ndarray:
    inc = update * grad < 0.0
    dec = np.invert(inc)
    gains = gains.copy()
    gains[inc] += 0.2
    gains[dec] *= 0.8
    np.clip(gains, min_gain, np.inf, out=gains)
    return gains


def norm(a: np.ndarray) -> float:
    return _t_sne.linalg.norm(a)


def divisible(a: int, b: int) -> bool:
    return a % b == 0


def difference(a: int, b: int) -> int:
    return a - b


def _gradient_descent(
    kind: str, p0: np.ndarray, it: int, max_iter: int, args: tuple, options: tuple, n_iter_check: int = 1,
    n_iter_without_progress: int = 300, momentum: float = 0.8, learning_rate: float = 200.0,
    min_gain: float = 0.01, min_grad_norm: float = 1e-7
) -> tuple:
    """Batch gradient descent with momentum and individual gains. The objective is given by its name."""
    p = flat_copy(p0)
    update = zeros_like(p)
    gains = ones_like(p)
    error = 1.7976931348623157e308
    best_error = 1.7976931348623157e308
    best_iter = it
    i = it

    for i in range(it, max_iter):  # type: int
        check_convergence = divisible(i + 1, n_iter_check)
        # only compute the error when needed
        parts = objective(kind, p, args, options, check_convergence or i + 1 == max_iter)
        error = number(parts, 0)
        grad = part(parts, 1)

        gains = adjusted(gains, update, grad, min_gain)
        grad = grad * gains
        update = momentum * update - learning_rate * grad
        p = p + update

        if check_convergence:
            grad_norm = norm(grad)
            if error < best_error:
                best_error = error
                best_iter = i
            elif difference(i, best_iter) > n_iter_without_progress:
                break
            if not grad_norm > min_grad_norm:
                break

    return p, error, i
