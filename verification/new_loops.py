"""Loops from libraries that Pythia 1.5 has not seen. Replace the example by your own list.

LOOPS: name -> (module, function, line of the `for`, run). A loop in a class is "Class.method".
`run(seed)` calls the library in the normal way and returns what training produced, as numbers and
arrays. Fix every random seed, or two runs can't be compared.
"""


def example(seed):
    from sklearn.cluster import KMeans
    from sklearn.datasets import make_blobs
    x = make_blobs(1500, 8, centers=6, cluster_std=3.0, random_state=seed)[0]
    m = KMeans(8, algorithm="lloyd", n_init=1, random_state=seed).fit(x)
    return m.cluster_centers_, m.labels_, m.inertia_, m.n_iter_


LOOPS = {
    "example, K-means": ("sklearn.cluster._kmeans", "_kmeans_single_lloyd", 703, example),
}
