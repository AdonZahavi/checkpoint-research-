"""16 loops from three libraries that played no part in writing Pythia 1.5.

The rule of check.py, applied to POT 0.9.5, scikit-image 0.24.0 and statsmodels 0.14.6, finds 59
loops. They were put in a random order (seed 20270114) and the first 16 are tested, none skipped.
`python cases_unseen.py` repeats the draw. Settings and return values are as in cases.py.
"""
import importlib
import random

import numpy as np

LIBRARIES = ("ot", "skimage", "statsmodels")


def positive(seed, *shape):
    return np.random.RandomState(seed).random_sample(shape) + 0.05


def histograms(seed, bins, count):
    x = positive(seed, bins, count)
    return x / x.sum(axis=0)


def cost(rows, columns):
    x, y = np.arange(rows)[:, None], np.arange(columns)[None, :]
    m = (x - y) ** 2.0
    return m / m.max()


def distances(seed, points):
    x = positive(seed, points, 2)
    return np.sqrt(((x[:, None] - x[None]) ** 2).sum(axis=-1))


def images(seed):
    x = positive(seed, 3, 16, 16)
    return x / x.sum(axis=(1, 2), keepdims=True)


def squared_difference(x, y):
    return (x - y) ** 2


def barycenter_unbalanced(f, seed, full):
    return f(positive(seed, 30, 4), cost(30, 30), 0.05, 1.0, numItermax=8 if full else 1000)


def sampled_gw(f, seed, full):
    uniform = np.full(20, 1 / 20)
    return f(distances(seed, 20), distances(seed + 1, 20), uniform, uniform, squared_difference,
             nb_samples_grad=5, epsilon=0.5, max_iter=6 if full else 40, random_state=seed)


def barycenter_log(f, seed, full):
    return f(histograms(seed, 30, 4), cost(30, 30), 0.02, numItermax=15 if full else 1000)


def semirelaxed_barycenters(f, seed, full):
    ys = [positive(seed + k, 12, 2) for k in range(3)]
    cs = [distances(seed + k, 12) for k in range(3)]
    return f(5, ys, cs, max_iter=4 if full else 100, tol=1e-12 if full else 1e-5, random_state=seed)


def dykstra(f, seed, full):
    p1, p2 = histograms(seed, 25, 1)[:, 0], histograms(seed + 1, 20, 1)[:, 0]
    return f(positive(seed, 25, 4), positive(seed + 1, 20, 4), positive(seed + 2, 4), p1, p2, 1e-10,
             1e-15 if full else 1e-6, 6 if full else 5000, False)


def convolutional(f, seed, full):
    return f(images(seed), 0.01, numItermax=15 if full else 10000, stopThr=1e-6)


def tau_iterative(f, seed, full):
    r = np.random.RandomState(seed)
    return f(r.normal(size=20) * 3, positive(seed, 20), atol=1e-9, maxiter=3 if full else 50)


def feasible_gls(f, seed, full):
    r = np.random.RandomState(seed)
    x = np.c_[np.ones(80), r.normal(size=(80, 2))]
    noise = r.normal(size=81)
    p, report = f(x @ [1.0, 2.0, -1.0] + noise[1:] + 0.6 * noise[:-1], x, order=(1, 0, 1),
                  max_iter=3 if full else 50, tolerance=1e-14 if full else 1e-8, arma_estimator="hannan_rissanen")
    return p.params, np.array([q.params for q in report.params]), np.array(report.differences[1:]), report.iterations


def gray_steps(f, seed, full):
    from scipy import ndimage
    image = positive(seed, 40, 40)
    out = np.empty_like(image)
    steps = [(np.ones((3, 3)), 6), (np.ones((3, 1)), 2)]
    result = f(ndimage.grey_erosion, image, steps, out, "reflect", 0.0)
    return result, out                      # out is given to be filled, so the caller may read it


def matrix_margins(f, seed, full):
    return f(positive(seed, 6, 5), maxiter=4 if full else 100, tol=1e-10)


def averaged_sgd(f, seed, full):
    return f(histograms(seed, 20, 1)[:, 0], histograms(seed + 1, 15, 1)[:, 0], cost(20, 15), 0.1,
             numItermax=60 if full else 200, random_state=seed)


def unmixing(f, seed, full):
    a, d = histograms(seed, 20, 1)[:, 0], histograms(seed + 1, 20, 4)
    return f(a, d, cost(20, 20), cost(4, 4), np.full(4, 0.25), 0.05, 0.05, 0.01,
             numItermax=8 if full else 1000, stopThr=1e-12 if full else 1e-5)


def projected_gradient(f, seed, full):
    from statsmodels.stats import correlation_tools
    target = positive(seed, 8, 3)
    weights = 1 + positive(seed + 1, 8, 3) * 20
    r = f(lambda x: float((weights * (x - target) ** 2).sum()), lambda x: 2 * weights * (x - target),
          positive(seed + 2, 8, 3), correlation_tools._project_correlation_factors,
          maxiter=5 if full else 500, ctol=1e-14 if full else 1e-2)
    return r.params, np.array(r.objective_values), r.Converged


def sgd(f, seed, full):
    return f(histograms(seed, 20, 1)[:, 0], histograms(seed + 1, 15, 1)[:, 0], cost(20, 15), 0.1, 4,
             60 if full else 200, 0.5, random_state=seed)


def by_name(module, function, run):
    return lambda seed, full: run(getattr(importlib.import_module(module), function), seed, full)


DRAW = [
    ("ot.unbalanced._sinkhorn", "barycenter_unbalanced_sinkhorn", 1635, barycenter_unbalanced),
    ("ot.gromov._estimators", "sampled_gromov_wasserstein", 401, sampled_gw),
    ("ot.bregman._barycenter", "_barycenter_sinkhorn_log", 438, barycenter_log),
    ("ot.gromov._semirelaxed", "semirelaxed_fgw_barycenters", 2064, semirelaxed_barycenters),
    ("ot.lowrank", "_LR_Dysktra", 270, dykstra),
    ("ot.bregman._convolutional", "_convolutional_barycenter2d_log", 256, convolutional),
    ("statsmodels.stats.meta_analysis", "_fit_tau_iterative", 658, tau_iterative),
    ("ot.bregman._convolutional", "_convolutional_barycenter2d_debiased_log", 528, convolutional),
    ("statsmodels.tsa.arima.estimators.gls", "gls", 188, feasible_gls),
    ("skimage.morphology.gray", "_iterate_gray_func", 26, gray_steps),
    ("statsmodels.distributions.tools", "nearest_matrix_margins", 185, matrix_margins),
    ("ot.stochastic", "averaged_sgd_entropic_transport", 207, averaged_sgd),
    ("ot.bregman._dictionary", "unmix", 129, unmixing),
    ("statsmodels.stats.correlation_tools", "_spg_optim", 359, projected_gradient),
    ("ot.bregman._convolutional", "_convolutional_barycenter2d", 169, convolutional),
    ("ot.stochastic", "sgd_entropic_regularization", 507, sgd),
]
CASES = {k: (function, module, function, line, by_name(module, function, run))
         for k, (module, function, line, run) in enumerate(DRAW, 1)}
DRAWN = []          # no manual lists for these loops


def main():
    from pathlib import Path
    from check import find_loops
    found = []
    for library in LIBRARIES:
        package = Path(importlib.util.find_spec(library).origin).parent
        found += [(library + "." + name[:-3].replace("/", "."), function, line)
                  for name, line, function in find_loops(package)]
    assert len(found) == 59, len(found)
    random.Random(20270114).shuffle(found)
    assert found[:16] == [d[:3] for d in DRAW]
    print("59 loops found, and the first 16 of the draw are the ones tested")


if __name__ == "__main__":
    import importlib.util
    main()
