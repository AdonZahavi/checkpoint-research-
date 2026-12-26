import numpy as np
from sklearn.decomposition import _fastica


def new(f):
    return f


@new
def part(parts: tuple, index: int) -> np.ndarray:
    return parts[index]


@new
def _sym_decorrelation(W: np.ndarray) -> np.ndarray:
    return _fastica._sym_decorrelation(W)


@new
def g(kind: str, x: np.ndarray, alpha: float) -> tuple:
    functions = {"_logcosh": _fastica._logcosh, "_exp": _fastica._exp, "_cube": _fastica._cube}
    return functions[kind](x, {"alpha": alpha})


@new
def as_column(a: np.ndarray) -> np.ndarray:
    return a[:, np.newaxis]


def limit(W1: np.ndarray, W: np.ndarray) -> float:
    return max(abs(abs(np.einsum("ij,ij->i", W1, W)) - 1))


def warn() -> None:
    _fastica.warnings.warn("FastICA did not converge.", _fastica.ConvergenceWarning)


def _ica_par(X: np.ndarray, tol: float, kind: str, alpha: float, max_iter: int, w_init: np.ndarray) -> tuple:
    """Parallel FastICA. The function g is given by its name."""
    W = _sym_decorrelation(w_init)
    p_ = X.shape[1] / 1
    for ii in range(max_iter):  # type: int
        parts = g(kind, np.dot(W, X), alpha)
        gwtx = part(parts, 0)
        g_wtx = part(parts, 1)
        W1 = _sym_decorrelation(np.dot(gwtx, X.T) / p_ - as_column(g_wtx) * W)
        lim = limit(W1, W)
        W = W1
        if lim < tol:
            break
    else:
        warn()

    return W, ii + 1
