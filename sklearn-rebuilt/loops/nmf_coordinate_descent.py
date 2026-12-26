import numpy as np
from sklearn.decomposition import _nmf
from sklearn.utils import check_array


def new(f):
    return f


@new
def part(parts: tuple, index: int) -> np.ndarray:
    return parts[index]


def number(parts: tuple, index: int) -> float:
    return parts[index]


def is_zero(x: float) -> bool:
    return x == 0


def converged(violation: float, violation_init: float, tol: float) -> bool:
    return violation / violation_init <= tol


@new
def c_ordered(X: np.ndarray) -> np.ndarray:
    return check_array(X, order="C")


@new
def _update_coordinate_descent(
    X: np.ndarray, W: np.ndarray, Ht: np.ndarray, l1_reg: float, l2_reg: float
) -> tuple:
    # Changes W in place. Pythia has no note for that, so W is also returned and assigned.
    violation = _nmf._update_coordinate_descent(X, W, Ht, l1_reg, l2_reg, False, None)
    return violation, W


def _fit_coordinate_descent(
    X: np.ndarray,
    W: np.ndarray,
    H: np.ndarray,
    tol: float = 1e-4,
    max_iter: int = 200,
    l1_reg_W: float = 0,
    l1_reg_H: float = 0,
    l2_reg_W: float = 0,
    l2_reg_H: float = 0,
    update_H: bool = True,
) -> tuple:
    """Compute Non-negative Matrix Factorization (NMF) with Coordinate Descent"""
    # so W and Ht are both in C order in memory
    Ht = c_ordered(H.T)
    violation_init = 0.0

    for n_iter in range(1, max_iter + 1):  # type: int
        violation = 0.0

        # Update W
        parts = _update_coordinate_descent(X, W, Ht, l1_reg_W, l2_reg_W)
        violation += number(parts, 0)
        W = part(parts, 1)
        # Update H
        if update_H:
            parts = _update_coordinate_descent(X.T, Ht, W, l1_reg_H, l2_reg_H)
            violation += number(parts, 0)
            Ht = part(parts, 1)

        if n_iter == 1:
            violation_init = violation

        if is_zero(violation_init):
            break

        if converged(violation, violation_init, tol):
            break

    return W, Ht.T, n_iter
