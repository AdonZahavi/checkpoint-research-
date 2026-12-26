"""t-SNE with exact pairwise similarities (fixed width instead of a perplexity search)."""
import numpy as np
from effects import new


@new
def similarities(x: np.ndarray) -> np.ndarray:
    d = ((x[:, None, :] - x[None, :, :]) ** 2).sum(axis=2)
    p = np.exp(-d)
    np.fill_diagonal(p, 0.0)
    return p / p.sum()


@new
def first_layout(x: np.ndarray) -> np.ndarray:
    return x[:, :2] * 1e-2


@new
def student_kernel(layout: np.ndarray) -> np.ndarray:
    d = ((layout[:, None, :] - layout[None, :, :]) ** 2).sum(axis=2)
    k = 1.0 / (1.0 + d)
    np.fill_diagonal(k, 0.0)
    return k


@new
def layout_gradient(p: np.ndarray, kernel: np.ndarray, layout: np.ndarray) -> np.ndarray:
    pull = (p - kernel / kernel.sum()) * kernel
    return 4.0 * (np.diag(pull.sum(axis=1)) - pull) @ layout


def run(x: np.ndarray, y: np.ndarray, xv: np.ndarray, yv: np.ndarray, steps: int, rate: float) -> tuple[np.ndarray, np.ndarray]:
    """Returns the two-dimensional layout and its velocity."""
    p = similarities(x)
    layout = first_layout(x)
    velocity = np.zeros((x.shape[0], 2))
    for step in range(steps):  # type: int
        kernel = student_kernel(layout)
        gradient = layout_gradient(p, kernel, layout)
        velocity = 0.5 * velocity - rate * gradient
        layout = layout + velocity
    return layout, velocity
