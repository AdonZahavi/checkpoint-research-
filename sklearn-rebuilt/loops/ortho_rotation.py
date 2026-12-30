import numpy as np


def new(f):
    return f


@new
def part(parts: tuple, index: int) -> np.ndarray:
    return parts[index]


def _ortho_rotation(
    components: np.ndarray, method: str = "varimax", tol: float = 1e-6, max_iter: int = 100
) -> np.ndarray:
    """Return rotated components."""
    nrow, ncol = components.shape
    rotation_matrix = np.eye(ncol, ncol, 0)
    var = 0

    for _ in range(max_iter):  # type: int
        comp_rot = np.dot(components, rotation_matrix)
        if method == "varimax":
            tmp = comp_rot * np.transpose((comp_rot**2).sum(axis=0) / nrow)
        elif method == "quartimax":
            tmp = 0.0
        usv = np.linalg.svd(np.dot(components.T, comp_rot**3 - tmp))
        u = part(usv, 0)
        s = part(usv, 1)
        v = part(usv, 2)
        rotation_matrix = np.dot(u, v)
        var_new = np.sum(s)
        if var != 0 and var_new < var * (1 + tol):
            break
        var = var_new

    return np.dot(components, rotation_matrix).T
