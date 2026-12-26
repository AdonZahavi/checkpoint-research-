import numpy as np
from sklearn.manifold import _mds


def new(f):
    return f


@new
def part(parts: tuple, index: int) -> np.ndarray:
    return parts[index]


@new
def euclidean_distances(X: np.ndarray) -> np.ndarray:
    return _mds.euclidean_distances(X)


@new
def monotonic(dis: np.ndarray, dissimilarities: np.ndarray) -> np.ndarray:
    """The original lines for metric=False."""
    n_samples = len(dis)
    sim_flat = ((1 - np.tri(n_samples)) * dissimilarities).ravel()
    dis_flat = dis.ravel()
    disparities = dis_flat.copy()
    disparities[sim_flat != 0] = _mds.IsotonicRegression().fit_transform(sim_flat[sim_flat != 0], dis_flat[sim_flat != 0])
    disparities = disparities.reshape((n_samples, n_samples))
    disparities *= np.sqrt((n_samples * (n_samples - 1) / 2) / (disparities**2).sum())
    return disparities


def raw_stress(dis: np.ndarray, disparities: np.ndarray, normalized_stress: bool) -> float:
    stress = ((dis.ravel() - disparities.ravel()) ** 2).sum() / 2
    if normalized_stress:
        stress = np.sqrt(stress / ((disparities.ravel() ** 2).sum() / 2))
    return stress


@new
def guttman(ratio: np.ndarray) -> np.ndarray:
    B = -ratio
    B[np.arange(len(B)), np.arange(len(B))] += ratio.sum(axis=1)
    return B


def spread(X: np.ndarray) -> float:
    return np.sqrt((X**2).sum(axis=1)).sum()


def _smacof_single(
    dissimilarities: np.ndarray, X: np.ndarray, metric: bool = True, max_iter: int = 300, eps: float = 1e-3,
    normalized_stress: bool = False
) -> tuple:
    """Multidimensional scaling with the SMACOF algorithm. X is the starting position."""
    n_samples = X.shape[0]
    old_stress = 0.0
    for it in range(max_iter):  # type: int
        # Compute distance and monotonic regression
        dis = euclidean_distances(X)
        if metric:
            disparities = dissimilarities
        else:
            disparities = monotonic(dis, dissimilarities)

        # Compute stress
        stress = raw_stress(dis, disparities, normalized_stress)
        # Update X using the Guttman transform
        dis[dis == 0] = 1e-5
        ratio = disparities / dis
        X = 1 / n_samples * np.dot(guttman(ratio), X)

        size = spread(X)
        if it > 0:
            if (old_stress - stress / size) < eps:
                break
        old_stress = stress / size

    return X, stress, it + 1
