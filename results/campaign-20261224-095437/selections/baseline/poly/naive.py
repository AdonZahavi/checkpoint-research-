from checkpoint import persist

"Polynomial regression of degree 2 trained by full-batch gradient descent on the squared\nerror: the inputs are expanded once, before the loop, into all features and all products of\ntwo features; the loop then fits a linear model on the expanded matrix.\n\nState carried between updates: the weights and the bias.\n"
import numpy as np
from effects import new


@new
def expand(x: np.ndarray) -> np.ndarray:
    """The features followed by every product of two features (i <= j), as a fresh matrix."""
    first, second = np.triu_indices(x.shape[1])
    return np.column_stack((x, x[:, first] * x[:, second]))


@new
def column_sums(matrix: np.ndarray) -> np.ndarray:
    """Reduce a two-dimensional batch to a fresh vector of bias gradients."""
    return matrix.sum(axis=0)


def run(
    x: np.ndarray, y: np.ndarray, initial_weights: np.ndarray, steps: int, rate: float
) -> tuple[np.ndarray, np.ndarray]:
    """Half mean squared error, full-batch gradient descent on the expanded features."""
    [bias, error, features, prediction, step, weights] = (None,) * 6
    features = expand(x)
    weights = initial_weights
    bias = np.zeros(1)
    with persist.Loader(__file__, locals()) as transaction:
        if transaction:
            [bias, error, features, prediction, step, weights] = transaction.move()
        for step in transaction.iterate(range(steps)):  # type: int
            prediction = np.dot(features, weights) + bias
            error = (prediction - y) / features.shape[0]
            weights = weights - rate * np.dot(features.T, error)
            bias = bias - rate * column_sums(error)
            transaction.commit(bias, error, features, prediction, step, weights)
    return (weights, bias)
