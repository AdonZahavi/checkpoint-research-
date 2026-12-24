"""Logistic regression trained by full-batch gradient descent on the cross-entropy loss
(the neural network of mlp.py without its hidden layer).

State carried between updates: the weights and the bias.
"""
import numpy as np
from scipy.special import expit
from effects import new


@new
def sigmoid(values: np.ndarray) -> np.ndarray:
    return expit(values)


@new
def column_sums(matrix: np.ndarray) -> np.ndarray:
    """Reduce a two-dimensional batch to a fresh vector of bias gradients."""
    return matrix.sum(axis=0)


def run(x: np.ndarray, y: np.ndarray, initial_weights: np.ndarray,
        steps: int, rate: float) -> tuple[np.ndarray, np.ndarray]:
    """Binary cross-entropy, full-batch gradient descent."""
    weights = initial_weights
    bias = np.zeros(1)
    for step in range(steps):  # type: int
        probability = sigmoid(np.dot(x, weights) + bias)
        error = (probability - y) / x.shape[0]
        weights = weights - rate * np.dot(x.T, error)
        bias = bias - rate * column_sums(error)
    return weights, bias
