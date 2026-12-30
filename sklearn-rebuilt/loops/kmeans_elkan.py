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


@new
def half_distances(centers: np.ndarray) -> np.ndarray:
    return _kmeans.euclidean_distances(centers) / 2


@new
def next_center(center_half_distances: np.ndarray) -> np.ndarray:
    return np.partition(np.asarray(center_half_distances), kth=1, axis=0)[1]


@new
def init_bounds(X: np.ndarray, centers: np.ndarray, center_half_distances: np.ndarray, labels: np.ndarray,
                n_threads: int) -> tuple:
    upper_bounds = np.zeros(len(X), dtype=X.dtype)
    lower_bounds = np.zeros((len(X), len(centers)), dtype=X.dtype)
    _kmeans.init_bounds_dense(X, centers, center_half_distances, labels, upper_bounds, lower_bounds,
                              n_threads=n_threads)
    return labels, upper_bounds, lower_bounds


# The compiled function changes these arrays in place. Pythia has no note for that, so they are also
# returned and assigned.
@new
def elkan_iter(
    X: np.ndarray, sample_weight: np.ndarray, centers: np.ndarray, centers_new: np.ndarray,
    weight_in_clusters: np.ndarray, center_half_distances: np.ndarray, distance_next_center: np.ndarray,
    upper_bounds: np.ndarray, lower_bounds: np.ndarray, labels: np.ndarray, center_shift: np.ndarray,
    n_threads: int, update_centers: int
) -> tuple:
    _kmeans.elkan_iter_chunked_dense(
        X, sample_weight, centers, centers_new, weight_in_clusters, center_half_distances, distance_next_center,
        upper_bounds, lower_bounds, labels, center_shift, n_threads, update_centers=bool(update_centers))
    return centers_new, weight_in_clusters, upper_bounds, lower_bounds, labels, center_shift


def _kmeans_single_elkan(
    X: np.ndarray, sample_weight: np.ndarray, centers_init: np.ndarray, max_iter: int = 300, tol: float = 1e-4,
    n_threads: int = 1
) -> tuple:
    """A single run of k-means elkan, for dense input."""
    n_samples = X.shape[0]
    n_clusters = centers_init.shape[0]
    centers = centers_init
    centers_new = zeros_like(centers)
    weight_in_clusters = np.zeros(n_clusters)
    center_shift = np.zeros(n_clusters)
    center_half_distances = half_distances(centers)
    distance_next_center = next_center(center_half_distances)
    labels_old = no_labels(n_samples)
    parts = init_bounds(X, centers, center_half_distances, no_labels(n_samples), n_threads)
    labels = part(parts, 0)
    upper_bounds = part(parts, 1)
    lower_bounds = part(parts, 2)

    strict_convergence = False

    for i in range(max_iter):  # type: int
        parts = elkan_iter(X, sample_weight, centers, centers_new, weight_in_clusters, center_half_distances,
                           distance_next_center, upper_bounds, lower_bounds, labels, center_shift, n_threads, 1)
        centers_new = part(parts, 0)
        weight_in_clusters = part(parts, 1)
        upper_bounds = part(parts, 2)
        lower_bounds = part(parts, 3)
        labels = part(parts, 4)
        center_shift = part(parts, 5)

        # compute new pairwise distances between centers and closest other
        # center of each center for next iterations
        center_half_distances = half_distances(centers_new)
        distance_next_center = next_center(center_half_distances)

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
        parts = elkan_iter(X, sample_weight, centers, centers, weight_in_clusters, center_half_distances,
                           distance_next_center, upper_bounds, lower_bounds, labels, center_shift, n_threads, 0)
        labels = part(parts, 4)

    inertia = _inertia(X, sample_weight, centers, labels, n_threads)

    return labels, inertia, centers, i + 1
