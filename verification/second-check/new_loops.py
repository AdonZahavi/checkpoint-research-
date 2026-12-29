"""Ten loops from four libraries that Pythia 1.5 has not seen. The list was written down before the first try.

LOOPS: name -> (module, function, line of the `for`, run). A loop in a class is "Class.method".
`run(seed)` calls the library in the normal way and returns what training produced, as numbers and
arrays. Fix every random seed, or two runs can't be compared.
Versions: hmmlearn 0.3.3, MiniSom 2.3.6, mlxtend 0.23.4, TensorLy 0.10.0. ROWS is the number of rows.
"""
import os

import numpy as np

ROWS = int(os.environ.get("ROWS", "300"))


def table(seed, classes=4):
    from sklearn.datasets import make_blobs
    return make_blobs(ROWS, 8, centers=classes, cluster_std=3.0, random_state=seed)


def tensor(seed):
    random = np.random.default_rng(seed)
    a, b, c = (random.normal(size=(n, 3)) for n in (ROWS // 10, 12, 10))
    return np.einsum("ir,jr,kr->ijk", a, b, c) + 0.3 * random.normal(size=(ROWS // 10, 12, 10))


def hidden_markov_model(seed):
    from hmmlearn.hmm import GaussianHMM
    m = GaussianHMM(4, n_iter=20, random_state=seed).fit(table(seed)[0], [ROWS // 2, ROWS - ROWS // 2])
    return m.startprob_, m.transmat_, m.means_, m.covars_, list(m.monitor_.history), m.monitor_.iter


def map_one_row(seed):
    from minisom import MiniSom
    m = MiniSom(6, 6, 8, random_seed=seed)
    m.train(table(seed)[0], 100, random_order=True)
    return m.get_weights()


def map_all_rows(seed):
    from minisom import MiniSom
    m = MiniSom(6, 6, 8, random_seed=seed)
    m.train_batch_offline(table(seed)[0], 12)
    return m.get_weights()


def perceptron(seed):
    from mlxtend.classifier import Perceptron
    m = Perceptron(epochs=12, random_seed=seed).fit(*table(seed, classes=2))
    return m.w_, m.b_, m.cost_


def softmax(seed):
    from mlxtend.classifier import SoftmaxRegression
    m = SoftmaxRegression(epochs=12, minibatches=5, random_seed=seed).fit(*table(seed))
    return m.w_, m.b_, m.cost_


def network(seed):
    from mlxtend.classifier import MultiLayerPerceptron
    m = MultiLayerPerceptron(eta=0.05, epochs=12, hidden_layers=[16], momentum=0.5, minibatches=5, random_seed=seed)
    m.fit(*table(seed))
    return m.w_, m.b_, m.cost_


def k_means(seed):
    from mlxtend.cluster import Kmeans
    m = Kmeans(6, max_iter=30, random_seed=seed).fit(table(seed)[0])
    return m.centroids_, m.clusters_, m.iterations_


def cp_decomposition(seed):
    from tensorly.decomposition import parafac
    (weights, factors), errors = parafac(tensor(seed), 4, n_iter_max=20, init="random", random_state=seed, return_errors=True)
    return weights, factors, errors


def robust_components(seed):
    from tensorly.decomposition import robust_pca
    return robust_pca(tensor(seed), n_iter_max=20, return_errors=True, verbose=0)


def tensor_regression(seed):
    from tensorly.regression import CPRegressor
    x = tensor(seed)
    m = CPRegressor(2, n_iter_max=20, random_state=seed, verbose=0).fit(x, x[:, :3, :3].sum((1, 2)))
    return m.weight_tensor_, m.vec_W_, m.norm_W_, m.n_iterations_


LOOPS = {
    "1 hmmlearn, HMM": ("hmmlearn.base", "_AbstractHMM.fit", 484, hidden_markov_model),
    "2 MiniSom, one row": ("minisom", "MiniSom.train", 536, map_one_row),
    "3 MiniSom, all rows": ("minisom", "MiniSom.train_batch_offline", 602, map_all_rows),
    "4 mlxtend, perceptron": ("mlxtend.classifier.perceptron", "Perceptron._fit", 79, perceptron),
    "5 mlxtend, softmax": ("mlxtend.classifier.softmax_regression", "SoftmaxRegression._fit", 148, softmax),
    "6 mlxtend, network": ("mlxtend.classifier.multilayerperceptron", "MultiLayerPerceptron._fit", 151, network),
    "7 mlxtend, K-means": ("mlxtend.cluster.kmeans", "Kmeans._fit", 95, k_means),
    "8 TensorLy, CP": ("tensorly.decomposition._cp", "parafac", 405, cp_decomposition),
    "9 TensorLy, robust PCA": ("tensorly.decomposition.robust_decomposition", "robust_pca", 106, robust_components),
    "10 TensorLy, regression": ("tensorly.regression.cp_regression", "CPRegressor.fit", 93, tensor_regression),
}
