from checkpoint import persist
import numpy as np
from scipy.special import expit
from effects import new


@new
def tanh(values: np.ndarray) -> np.ndarray:
    return np.tanh(values)


@new
def sigmoid(values: np.ndarray) -> np.ndarray:
    return expit(values)


@new
def column_sums(matrix: np.ndarray) -> np.ndarray:
    """Reduce a two-dimensional batch to a fresh vector of bias gradients."""
    return matrix.sum(axis=0)


def run(
    x: np.ndarray,
    y: np.ndarray,
    initial_hidden: np.ndarray,
    initial_output: np.ndarray,
    steps: int,
    rate: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One hidden layer, binary cross-entropy, full-batch gradient descent."""
    [
        error,
        hidden,
        hidden_bias,
        hidden_error,
        hidden_weights,
        output_bias,
        output_weights,
        probability,
        step,
    ] = (None,) * 9
    hidden_weights = initial_hidden
    output_weights = initial_output
    hidden_bias = np.zeros(initial_hidden.shape[1])
    output_bias = np.zeros(1)
    with persist.Loader(__file__, locals()) as transaction:
        if transaction:
            [
                error,
                hidden,
                hidden_bias,
                hidden_error,
                hidden_weights,
                output_bias,
                output_weights,
                probability,
                step,
            ] = transaction.move()
        for step in transaction.iterate(range(steps)):  # type: int
            hidden = tanh(np.dot(x, hidden_weights) + hidden_bias)
            probability = sigmoid(np.dot(hidden, output_weights) + output_bias)
            error = (probability - y) / x.shape[0]
            hidden_error = np.dot(error, output_weights.T) * (1.0 - hidden * hidden)
            output_weights = output_weights - rate * np.dot(hidden.T, error)
            output_bias = output_bias - rate * column_sums(error)
            hidden_weights = hidden_weights - rate * np.dot(x.T, hidden_error)
            hidden_bias = hidden_bias - rate * column_sums(hidden_error)
            transaction.commit(
                error,
                hidden,
                hidden_bias,
                hidden_error,
                hidden_weights,
                output_bias,
                output_weights,
                probability,
                step,
            )
    return (hidden_weights, output_weights, hidden_bias, output_bias)
