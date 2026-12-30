"""Put the rebuilt loops into scikit-learn, so that its own classes call them.

An adapter turns scikit-learn's arguments into the typed arguments of the rebuilt loop, and its
result back. This covers the settings used in ../outside-loops/cases.py, not every option.
"""
import importlib
import inspect

import numpy as np

EPS = np.finfo(np.float64).eps


def affinity_propagation(run, S, *, preference, convergence_iter, max_iter, damping, verbose, return_n_iter, random_state):
    centers, labels, n_iter = run(S, random_state.standard_normal(size=S.shape), np.asarray(preference).ravel(),
                                  convergence_iter, max_iter, damping)
    return (centers, labels, n_iter) if return_n_iter else (centers, labels)


def bistochastic(run, X, max_iter=1000, tol=1e-5):
    return run(X, max_iter, tol)


def kmeans(run, X, sample_weight, centers_init, max_iter=300, verbose=False, tol=1e-4, n_threads=1):
    return run(X, sample_weight, centers_init, max_iter, tol, n_threads)


def graphical_lasso(run, emp_cov, alpha, *, cov_init=None, mode="cd", tol=1e-4, enet_tol=1e-4, max_iter=100,
                    verbose=False, eps=EPS):
    assert cov_init is None and mode == "cd"
    covariance, precision, costs, gaps, n_iter = run(emp_cov, alpha, tol, enet_tol, max_iter, float(eps))
    return covariance, precision, list(zip(costs, gaps)), n_iter


def pls_power(run, X, Y, mode="A", max_iter=500, tol=1e-06, norm_y_weights=False):
    return run(X, Y, mode, max_iter, tol, norm_y_weights)


def dictionary_learning(run, X, n_components, *, alpha, max_iter, tol, method, n_jobs, dict_init, code_init, callback,
                        verbose, random_state, return_n_iter, positive_dict, positive_code, method_max_iter):
    assert dict_init is None and code_init is None and callback is None and return_n_iter
    return run(X, n_components, alpha, max_iter, tol, method, random_state.get_state(), positive_dict, positive_code,
               method_max_iter)


def ortho_rotation(run, components, method="varimax", tol=1e-6, max_iter=100):
    return run(components, method, tol, max_iter)


def fast_ica(run, X, tol, g, fun_args, max_iter, w_init):
    return run(X, tol, g.__name__, fun_args.get("alpha", 1.0), max_iter, w_init)


def nmf_coordinate_descent(run, X, W, H, tol=1e-4, max_iter=200, l1_reg_W=0, l1_reg_H=0, l2_reg_W=0, l2_reg_H=0,
                           update_H=True, verbose=0, shuffle=False, random_state=None):
    assert not shuffle
    return run(X, W, H, tol, max_iter, l1_reg_W, l1_reg_H, l2_reg_W, l2_reg_H, update_H)


def nmf_multiplicative(run, X, W, H, beta_loss="frobenius", max_iter=200, tol=1e-4, l1_reg_W=0, l1_reg_H=0, l2_reg_W=0,
                       l2_reg_H=0, update_H=True, verbose=0):
    return run(X, W, H, beta_loss, max_iter, tol, l1_reg_W, l1_reg_H, l2_reg_W, l2_reg_H, update_H, verbose)


def bagging(run, n_estimators, ensemble, X, y, seeds, total_n_estimators, verbose, check_input, fit_params):
    return run(n_estimators, ensemble, X, y, seeds, check_input, fit_params)


def spatial_median(run, X, max_iter=300, tol=1.0e-3):
    return run(X, max_iter, tol)


def mds(run, dissimilarities, metric=True, n_components=2, init=None, max_iter=300, verbose=0, eps=1e-3,
        random_state=None, normalized_stress=False):
    n = len(dissimilarities)
    start = random_state.uniform(size=n * n_components).reshape((n, n_components)) if init is None else init
    return run(dissimilarities, start, metric, max_iter, eps, normalized_stress)


def tsne(run, objective, p0, it, max_iter, n_iter_check=1, n_iter_without_progress=300, momentum=0.8,
         learning_rate=200.0, min_gain=0.01, min_grad_norm=1e-7, verbose=0, args=None, kwargs=None):
    options = {k: v for k, v in (kwargs or {}).items() if k != "compute_error"}
    return run(objective.__name__, p0, it, max_iter, tuple(args or ()), tuple(sorted(options.items())), n_iter_check,
               n_iter_without_progress, momentum, learning_rate, min_gain, min_grad_norm)


def range_finder(run, A, *, size, n_iter, power_iteration_normalizer="auto", random_state=None):
    # The rebuilt loop takes the state of the generator: the original Pythia recognises a restart by
    # the printed form of all values, and a generator object prints its memory address.
    before = random_state.get_state()
    random_state.normal(size=(A.shape[1], size))         # leave the caller's generator as scikit-learn does
    return run(A, size, n_iter, power_iteration_normalizer, before)


# number in ../outside-loops/cases.py: (file in loops/, function, adapter)
REBUILT = {
    1: ("affinity_propagation", "_affinity_propagation", affinity_propagation),
    2: ("bistochastic", "_bistochastic_normalize", bistochastic),
    3: ("kmeans_elkan", "_kmeans_single_elkan", kmeans),
    4: ("kmeans_lloyd", "_kmeans_single_lloyd", kmeans),
    5: ("graphical_lasso", "_graphical_lasso", graphical_lasso),
    6: ("pls_power", "_get_first_singular_vectors_power_method", pls_power),
    7: ("dictionary_learning", "_dict_learning", dictionary_learning),
    8: ("ortho_rotation", "_ortho_rotation", ortho_rotation),
    9: ("fast_ica", "_ica_par", fast_ica),
    10: ("nmf_coordinate_descent", "_fit_coordinate_descent", nmf_coordinate_descent),
    11: ("nmf_multiplicative", "_fit_multiplicative_update", nmf_multiplicative),
    12: ("bagging", "_parallel_build_estimators", bagging),
    13: ("spatial_median", "_spatial_median", spatial_median),
    14: ("mds", "_smacof_single", mds),
    15: ("tsne", "_gradient_descent", tsne),
    16: ("range_finder", "randomized_range_finder", range_finder),
}


def install(number, library_module, function):
    """Make scikit-learn call `function`, the rebuilt loop or a checkpointing version of it."""
    _, name, adapter = REBUILT[number]
    module = importlib.import_module(library_module)

    def replacement(*arguments, **options):
        return adapter(function, *arguments, **options)

    assert callable(inspect.unwrap(getattr(module, name)))
    setattr(module, name, replacement)
