import numpy as np
from sklearn.covariance import _graph_lasso


def new(f):
    return f


@new
def part(parts: tuple, index: int) -> np.ndarray:
    return parts[index]


@new
def start(emp_cov: np.ndarray) -> tuple:
    """The original lines before the loop, without cov_init."""
    covariance_ = emp_cov.copy()
    covariance_ *= 0.95
    diagonal = emp_cov.flat[:: len(emp_cov) + 1]
    covariance_.flat[:: len(emp_cov) + 1] = diagonal
    return covariance_, _graph_lasso.linalg.pinvh(covariance_)


# One update visits every feature and changes both matrices in place. Pythia has no note for that, so
# they are also returned and assigned. These are the original lines for mode "cd".
@new
def all_features(emp_cov: np.ndarray, covariance_: np.ndarray, precision_: np.ndarray, alpha: float,
                 enet_tol: float, max_iter: int, eps: float) -> tuple:
    n_features = len(emp_cov)
    indices = np.arange(n_features)
    sub_covariance = np.copy(covariance_[1:, 1:], order="C")
    for idx in range(n_features):
        if idx > 0:
            di = idx - 1
            sub_covariance[di] = covariance_[di][indices != idx]
            sub_covariance[:, di] = covariance_[:, di][indices != idx]
        else:
            sub_covariance[:] = covariance_[1:, 1:]
        row = emp_cov[idx, indices != idx]
        with np.errstate(over="raise", invalid="ignore"):
            coefs = -(precision_[indices != idx, idx] / (precision_[idx, idx] + 1000 * eps))
            coefs, _, _, _ = _graph_lasso.cd_fast.enet_coordinate_descent_gram(
                coefs, alpha, 0, sub_covariance, row, row, max_iter, enet_tol,
                _graph_lasso.check_random_state(None), False)
        precision_[idx, idx] = 1.0 / (covariance_[idx, idx] - np.dot(covariance_[indices != idx, idx], coefs))
        precision_[indices != idx, idx] = -precision_[idx, idx] * coefs
        precision_[idx, indices != idx] = -precision_[idx, idx] * coefs
        coefs = np.dot(sub_covariance, coefs)
        covariance_[idx, indices != idx] = coefs
        covariance_[indices != idx, idx] = coefs
    if not np.isfinite(precision_.sum()):
        raise FloatingPointError("The system is too ill-conditioned for this solver")
    return covariance_, precision_


def _dual_gap(emp_cov: np.ndarray, precision_: np.ndarray, alpha: float) -> float:
    return _graph_lasso._dual_gap(emp_cov, precision_, alpha)


def _objective(mle: np.ndarray, precision_: np.ndarray, alpha: float) -> float:
    return _graph_lasso._objective(mle, precision_, alpha)


def size(x: float) -> float:
    return np.abs(x)


def warn(max_iter: int, d_gap: float) -> None:
    _graph_lasso.warnings.warn("graphical_lasso: did not converge", _graph_lasso.ConvergenceWarning)


def _graphical_lasso(
    emp_cov: np.ndarray, alpha: float, tol: float = 1e-4, enet_tol: float = 1e-4, max_iter: int = 100,
    eps: float = 2.220446049250313e-16
) -> tuple:
    """Sparse inverse covariance, for mode "cd" without a starting value."""
    parts = start(emp_cov)
    covariance_ = part(parts, 0)
    precision_ = part(parts, 1)
    costs = list[float]()
    gaps = list[float]()
    d_gap = 0.0
    for i in range(max_iter):  # type: int
        parts = all_features(emp_cov, covariance_, precision_, alpha, enet_tol, max_iter, eps)
        covariance_ = part(parts, 0)
        precision_ = part(parts, 1)
        d_gap = _dual_gap(emp_cov, precision_, alpha)
        cost = _objective(emp_cov, precision_, alpha)
        costs.append(cost)
        gaps.append(d_gap)
        if size(d_gap) < tol:
            break
    else:
        warn(max_iter, d_gap)
    return covariance_, precision_, costs, gaps, i + 1
