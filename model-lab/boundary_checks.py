"""Exercise the fresh-result contracts trusted by Pythia on the tested libraries."""
import numpy as np

import forest
import gmm
import mlp
from cases import make_case


def check_fresh(function, *args):
    arrays = [a for a in args if isinstance(a, np.ndarray)]
    original = [a.copy() for a in arrays]
    first = function(*args)
    second = function(*args)
    for result in (first, second):
        assert isinstance(result, np.ndarray) and np.isfinite(result).all()
        assert all(not np.shares_memory(result, a) for a in arrays)
    assert not np.shares_memory(first, second)
    np.testing.assert_array_equal(first, second)
    for a, before in zip(arrays, original):
        np.testing.assert_array_equal(a, before)
    return first


def check_helpers():
    for dataset in ("256", "real"):
        for seed in (11, 29, 47):
            (x, y, seeds, _, depth), _, _ = make_case("forest", dataset, seed, 5)
            check_fresh(forest.fit_tree, x, y, seeds, 1, depth)
            (x, w, m, v, _), _, _ = make_case("gmm", dataset, seed, 5)
            r = check_fresh(gmm.responsibilities, x, w, m, v)
            np.testing.assert_allclose(r.sum(axis=1), 1.0)
            check_fresh(gmm.diagonal_variances, x, r, m, r.sum(axis=0))
            (x, _, a, b, _, _), _, _ = make_case("mlp", dataset, seed, 5)
            hidden = check_fresh(mlp.tanh, x @ a)
            check_fresh(mlp.sigmoid, hidden @ b)
            check_fresh(mlp.column_sums, hidden)
    return {"data": ["256", "real"], "seeds": [11, 29, 47],
            "functions": ["fit_tree", "responsibilities", "diagonal_variances",
                          "tanh", "sigmoid", "column_sums"], "passed": True}
