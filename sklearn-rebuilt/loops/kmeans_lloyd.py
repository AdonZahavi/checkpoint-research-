import numpy as np
from sklearn.cluster import _kmeans


def new(f):
    return f


@new
def part(parts: tuple, index: int) -> np.ndarray:
    return parts[index]


@new
def zeros_like(a: np.ndarray) -> np.ndarray:
    return np.zeros_like(a)


@new
def copy(a: np.ndarray) -> np.ndarray:
    return a.copy()


@new
def no_labels(n: int) -> np.ndarray:
    return np.full(n, -1, dtype=np.int32)


def same(a: np.ndarray, b: np.ndarray) -> bool:
    return np.array_equal(a, b)


def _inertia(X: np.ndarray, sample_weight: np.ndarray, centers: np.ndarray, labels: np.ndarray, n_threads: int) -> float:
    return _kmeans._inertia_dense(X, sample_weight, centers, labels, n_threads)


# The compiled function changes these arrays in place. Pythia has no note for that, so they are also
# returned and assigned.
@new
def lloyd_iter(
    X: np.ndarray, sample_weight: np.ndarray, centers: np.ndarray, centers_new: np.ndarray,
    weight_in_clusters: np.ndarray, labels: np.ndarray, center_shift: np.ndarray, n_threads: int,
    update_centers: int
) -> tuple:
    with _kmeans._threadpool_controller.limit(limits=1, user_api="blas"):
        _kmeans.lloyd_iter_chunked_dense(X, sample_weight, centers, centers_new, weight_in_clusters, labels,
                                         center_shift, n_threads, update_centers=bool(update_centers))
    return centers_new, weight_in_clusters, labels, center_shift


def _kmeans_single_lloyd(
    X: np.ndarray, sample_weight: np.ndarray, centers_init: np.ndarray, max_iter: int = 300, tol: float = 1e-4,
    n_threads: int = 1
) -> tuple:
    """A single run of k-means lloyd, for dense input."""
    n_clusters = centers_init.shape[0]
    centers = centers_init
    centers_new = zeros_like(centers)
    labels = no_labels(X.shape[0])
    labels_old = copy(labels)
    weight_in_clusters = np.zeros(n_clusters)
    center_shift = np.zeros(n_clusters)

    strict_convergence = False

    for i in range(max_iter):  # type: int
        parts = lloyd_iter(X, sample_weight, centers, centers_new, weight_in_clusters, labels, center_shift,
                           n_threads, 1)
        centers_new = part(parts, 0)
        weight_in_clusters = part(parts, 1)
        labels = part(parts, 2)
        center_shift = part(parts, 3)

        previous = centers
        centers = centers_new
        centers_new = previous

        if same(labels, labels_old):
            # First check the labels for strict convergence.
            strict_convergence = True
            break
        else:
            # No strict convergence, check for tol based convergence.
            center_shift_tot = (center_shift**2).sum()
            if not center_shift_tot > tol:
                break

        labels_old = copy(labels)

    if not strict_convergence:
        # rerun E-step so that predicted labels match cluster centers
        parts = lloyd_iter(X, sample_weight, centers, centers, weight_in_clusters, labels, center_shift,
                           n_threads, 0)
        labels = part(parts, 2)

    inertia = _inertia(X, sample_weight, centers, labels, n_threads)

    return labels, inertia, centers, i + 1
