"""One real scikit-learn call per loop. The loop is reached through the public API.

Each case has two settings: `stops` ends when scikit-learn's own test says so, `full` runs every
planned update, so that the saved iterator is already used up after the last save.
Every case takes a seed and returns numbers and arrays that must be equal byte for byte.
"""
import warnings

import numpy as np

warnings.filterwarnings("ignore")


def blobs(seed, samples=400, features=8, centers=6, spread=3.0):
    from sklearn.datasets import make_blobs
    return make_blobs(samples, features, centers=centers, cluster_std=spread, random_state=seed)[0]


def numbers(seed, *shape):
    return np.random.RandomState(seed).random_sample(shape)


def affinity_propagation(seed, full):
    from sklearn.cluster import AffinityPropagation
    m = AffinityPropagation(max_iter=12 if full else 200, random_state=seed).fit(blobs(seed, 150))
    return m.cluster_centers_indices_, m.labels_, m.n_iter_


def bistochastic(seed, full):
    from sklearn.cluster import _bicluster
    return _bicluster._bistochastic_normalize(numbers(seed, 60, 40) + 0.01, max_iter=4 if full else 1000)


def kmeans(algorithm, seed, full):
    from sklearn.cluster import KMeans
    m = KMeans(8, algorithm=algorithm, n_init=1, max_iter=5 if full else 300, random_state=seed).fit(blobs(seed, 1500))
    return m.cluster_centers_, m.labels_, m.inertia_, m.n_iter_


def graphical_lasso(seed, full):
    from sklearn.covariance import GraphicalLasso
    x = np.random.RandomState(seed).multivariate_normal(np.zeros(15), np.eye(15) + 0.6, size=80)
    m = GraphicalLasso(alpha=0.02, max_iter=4 if full else 100, tol=1e-9 if full else 1e-6).fit(x)
    return m.covariance_, m.precision_, m.n_iter_, np.array(m.costs_)


def pls_power(seed, full):
    from sklearn.cross_decomposition import PLSCanonical
    x = numbers(seed, 100, 12)
    y = x @ numbers(seed + 1, 12, 6) + 3 * numbers(seed + 2, 100, 6)
    m = PLSCanonical(n_components=1, max_iter=5 if full else 500, tol=1e-12).fit(x, y)
    return m.x_weights_, m.y_weights_, np.array(m.n_iter_)


def dictionary_learning(seed, full):
    from sklearn.decomposition import DictionaryLearning
    m = DictionaryLearning(8, alpha=0.5, max_iter=5 if full else 40, tol=1e-3, fit_algorithm="cd",
                           random_state=seed).fit(blobs(seed, 80, 12))
    return m.components_, np.array(m.error_), m.n_iter_


def ortho_rotation(seed, full):
    from sklearn.decomposition import _factor_analysis
    return _factor_analysis._ortho_rotation(numbers(seed, 60, 10) - 0.4, max_iter=5 if full else 100, tol=1e-6)


def fast_ica(seed, full):
    from sklearn.decomposition import FastICA
    signals = np.random.RandomState(seed).laplace(size=(600, 6))
    m = FastICA(6, max_iter=4 if full else 200, tol=1e-6, random_state=seed).fit(signals @ numbers(seed, 6, 6))
    return m.components_, m.mixing_, m.n_iter_


def nmf(solver, seed, full):
    from sklearn.decomposition import NMF
    m = NMF(6, solver=solver, init="random", max_iter=12 if full else 400, tol=1e-9 if full else 1e-3,
            random_state=seed)
    w = m.fit_transform(numbers(seed, 120, 40))
    return w, m.components_, m.n_iter_, m.reconstruction_err_


def bagging(seed, full):
    from sklearn.ensemble import BaggingClassifier
    x = blobs(seed, 200)
    y = (x[:, 0] + x[:, 1] > 0).astype(int)
    m = BaggingClassifier(n_estimators=12, max_features=0.7, random_state=seed).fit(x, y)
    return m.predict_proba(x), np.concatenate([t.tree_.threshold for t in m.estimators_])


def spatial_median(seed, full):
    from sklearn.linear_model import TheilSenRegressor
    x = numbers(seed, 60, 4)
    y = x @ np.arange(1.0, 5.0) + np.random.RandomState(seed).standard_t(2, size=60)
    m = TheilSenRegressor(max_subpopulation=500, max_iter=4 if full else 300, tol=1e-6, random_state=seed).fit(x, y)
    return m.coef_, m.intercept_, m.n_iter_


def mds(seed, full):
    from sklearn.manifold import MDS
    m = MDS(n_init=1, max_iter=6 if full else 300, eps=1e-12 if full else 1e-4, random_state=seed).fit(blobs(seed, 60))
    return m.embedding_, m.stress_, m.n_iter_


def tsne(seed, full):
    from sklearn.manifold import TSNE
    m = TSNE(n_iter=260 if full else 300, perplexity=10, random_state=seed, init="random").fit(blobs(seed, 60))
    return m.embedding_, m.kl_divergence_, m.n_iter_


def range_finder(seed, full):
    from sklearn.utils.extmath import randomized_svd
    return randomized_svd(numbers(seed, 200, 80), 10, n_iter=8, random_state=np.random.RandomState(seed))


# number in the frozen list: (short name, module, function, line, run)
CASES = {
    1: ("affinity_propagation", "sklearn.cluster._affinity_propagation", "_affinity_propagation", 87, affinity_propagation),
    2: ("bistochastic", "sklearn.cluster._bicluster", "_bistochastic_normalize", 54, bistochastic),
    3: ("kmeans_elkan", "sklearn.cluster._kmeans", "_kmeans_single_elkan", 554, lambda *a: kmeans("elkan", *a)),
    4: ("kmeans_lloyd", "sklearn.cluster._kmeans", "_kmeans_single_lloyd", 703, lambda *a: kmeans("lloyd", *a)),
    5: ("graphical_lasso", "sklearn.covariance._graph_lasso", "_graphical_lasso", 120, graphical_lasso),
    6: ("pls_power", "sklearn.cross_decomposition._pls", "_get_first_singular_vectors_power_method", 87, pls_power),
    7: ("dictionary_learning", "sklearn.decomposition._dict_learning", "_dict_learning", 608, dictionary_learning),
    8: ("ortho_rotation", "sklearn.decomposition._factor_analysis", "_ortho_rotation", 445, ortho_rotation),
    9: ("fast_ica", "sklearn.decomposition._fastica", "_ica_par", 116, fast_ica),
    10: ("nmf_coordinate_descent", "sklearn.decomposition._nmf", "_fit_coordinate_descent", 500, lambda *a: nmf("cd", *a)),
    11: ("nmf_multiplicative", "sklearn.decomposition._nmf", "_fit_multiplicative_update", 835, lambda *a: nmf("mu", *a)),
    12: ("bagging", "sklearn.ensemble._bagging", "_parallel_build_estimators", 127, bagging),
    13: ("spatial_median", "sklearn.linear_model._theil_sen", "_spatial_median", 121, spatial_median),
    14: ("mds", "sklearn.manifold._mds", "_smacof_single", 126, mds),
    15: ("tsne", "sklearn.manifold._t_sne", "_gradient_descent", 398, tsne),
    16: ("range_finder", "sklearn.utils.extmath", "randomized_range_finder", 339, range_finder),
}
DRAWN = [1, 11, 16, 5, 10, 13, 8, 3]
