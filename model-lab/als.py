"""Matrix factorization for a recommender, trained by alternating least squares (ALS):
ratings[u, i] is approximated by users[u] . items[i] on the observed entries. Each update
solves a small ridge regression for every user (items fixed), then for every item (users fixed).

State carried between updates: the item factors (the user factors are rebuilt from them at
the start of every update, and are returned at the end).
"""
import numpy as np
from effects import new


@new
def solve_rows(ratings: np.ndarray, mask: np.ndarray, factors: np.ndarray, reg: float) -> np.ndarray:
    """For every row r: the vector v minimizing sum over observed j of
    (ratings[r, j] - v . factors[j])**2 + reg * |v|**2, as a fresh matrix."""
    grams = np.einsum("rj,jk,jl->rkl", mask, factors, factors) + reg * np.eye(factors.shape[1])
    targets = np.dot(mask * ratings, factors)
    return np.linalg.solve(grams, targets[:, :, None])[:, :, 0]


@new
def columns(matrix: np.ndarray) -> np.ndarray:
    """The transposed matrix as a fresh array (one row per item)."""
    return matrix.T.copy(order="C")


@new
def no_users(ratings: np.ndarray, items: np.ndarray) -> np.ndarray:
    return np.zeros((ratings.shape[0], items.shape[1]))


def run(ratings: np.ndarray, mask: np.ndarray, initial_items: np.ndarray,
        steps: int, reg: float) -> tuple[np.ndarray, np.ndarray]:
    """`steps` alternating sweeps: all users, then all items."""
    items = initial_items
    users = no_users(ratings, initial_items)
    item_ratings = columns(ratings)
    item_mask = columns(mask)
    for step in range(steps):  # type: int
        users = solve_rows(ratings, mask, items, reg)
        items = solve_rows(item_ratings, item_mask, users, reg)
    return users, items
