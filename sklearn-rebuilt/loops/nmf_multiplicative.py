import numpy as np
from sklearn.decomposition import _nmf

EPS: float = np.finfo(np.float64).eps


def new(f):
    return f


@new
def part(parts: tuple, index: int) -> np.ndarray:
    return parts[index]


def remainder(a: int, b: int) -> int:
    return a % b


def _beta_loss_to_float(beta_loss: str) -> float:
    return _nmf._beta_loss_to_float(beta_loss)


def _beta_divergence(X: np.ndarray, W: np.ndarray, H: np.ndarray, beta: float, square_root) -> float:
    return _nmf._beta_divergence(X, W, H, beta, square_root=square_root)


# These two change W (or H) in place and return that same array. Pythia has no note for a function
# that changes its argument, so they are declared as returning a new one.
@new
def _multiplicative_update_w(
    X: np.ndarray, W: np.ndarray, H: np.ndarray, beta_loss: float, l1_reg_W: float, l2_reg_W: float,
    gamma: float, H_sum, HHt, XHt, update_H: bool
) -> tuple:
    return _nmf._multiplicative_update_w(X, W, H, beta_loss, l1_reg_W, l2_reg_W, gamma, H_sum, HHt, XHt, update_H)


@new
def _multiplicative_update_h(
    X: np.ndarray, W: np.ndarray, H: np.ndarray, beta_loss: float, l1_reg_H: float, l2_reg_H: float,
    gamma: float
) -> np.ndarray:
    return _nmf._multiplicative_update_h(X, W, H, beta_loss, l1_reg_H, l2_reg_H, gamma)


def _fit_multiplicative_update(
    X: np.ndarray,
    W: np.ndarray,
    H: np.ndarray,
    beta_loss: str = "frobenius",
    max_iter: int = 200,
    tol: float = 1e-4,
    l1_reg_W: float = 0,
    l1_reg_H: float = 0,
    l2_reg_W: float = 0,
    l2_reg_H: float = 0,
    update_H: bool = True,
    verbose: int = 0,
) -> tuple:
    """Compute Non-negative Matrix Factorization with Multiplicative Update."""
    beta_loss = _beta_loss_to_float(beta_loss)

    # gamma for Maximization-Minimization (MM) algorithm [Fevotte 2011]
    if beta_loss < 1:
        gamma = 1.0 / (2.0 - beta_loss)
    elif beta_loss > 2:
        gamma = 1.0 / (beta_loss - 1.0)
    else:
        gamma = 1.0

    # used for the convergence criterion
    error_at_init = _beta_divergence(X, W, H, beta_loss, square_root=True)
    previous_error = error_at_init

    H_sum, HHt, XHt = None, None, None
    for n_iter in range(1, max_iter + 1):  # type: int
        # update W
        # H_sum, HHt and XHt are saved and reused if not update_H
        parts = _multiplicative_update_w(
            X,
            W,
            H,
            beta_loss=beta_loss,
            l1_reg_W=l1_reg_W,
            l2_reg_W=l2_reg_W,
            gamma=gamma,
            H_sum=H_sum,
            HHt=HHt,
            XHt=XHt,
            update_H=update_H,
        )
        W = part(parts, 0)
        H_sum = part(parts, 1)
        HHt = part(parts, 2)
        XHt = part(parts, 3)

        # necessary for stability with beta_loss < 1
        if beta_loss < 1:
            W[W < EPS] = 0.0

        # update H (only at fit or fit_transform)
        if update_H:
            H = _multiplicative_update_h(
                X,
                W,
                H,
                beta_loss=beta_loss,
                l1_reg_H=l1_reg_H,
                l2_reg_H=l2_reg_H,
                gamma=gamma,
            )

            # These values will be recomputed since H changed
            H_sum, HHt, XHt = None, None, None

            # necessary for stability with beta_loss < 1
            if beta_loss <= 1:
                H[H < EPS] = 0.0

        # test convergence criterion every 10 iterations
        if tol > 0 and remainder(n_iter, 10) == 0:
            error = _beta_divergence(X, W, H, beta_loss, square_root=True)

            if verbose:
                print("Epoch %02d reached, error: %f" % (n_iter, error))

            if (previous_error - error) / error_at_init < tol:
                break
            previous_error = error

    # do not print if we have already printed in the convergence test
    if verbose and (tol == 0 or remainder(n_iter, 10) != 0):
        print("Epoch %02d reached." % n_iter)

    return W, H, n_iter
