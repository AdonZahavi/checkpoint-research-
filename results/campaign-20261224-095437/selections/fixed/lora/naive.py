from checkpoint import persist

"A small transformer layer fine-tuned with LoRA: one self-attention block and a linear head\nwhose weights are frozen, plus trainable low-rank adapters on the query and value projections\n(effective weight = frozen + up @ down). Full-batch gradient descent on the cross-entropy loss;\nonly the four adapter matrices change.\n\nState carried between updates: the four adapter matrices.\n"
import numpy as np
from scipy.special import expit
from effects import new


@new
def adapted_projection(
    tokens: np.ndarray, weight: np.ndarray, up: np.ndarray, down: np.ndarray
) -> np.ndarray:
    """tokens @ (weight + up @ down), for every sequence and position."""
    return np.dot(tokens, weight + np.dot(up, down))


@new
def frozen_projection(tokens: np.ndarray, weight: np.ndarray) -> np.ndarray:
    return np.dot(tokens, weight)


@new
def attention(queries: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """Softmax attention weights [sequence, position, attended position]."""
    scores = np.einsum("ntd,nsd->nts", queries, keys) / np.sqrt(queries.shape[2])
    scores = np.exp(scores - scores.max(axis=2, keepdims=True))
    return scores / scores.sum(axis=2, keepdims=True)


@new
def pooled(weights: np.ndarray, values: np.ndarray) -> np.ndarray:
    """The attention output averaged over the positions: one vector per sequence."""
    return np.einsum("nts,nsd->nd", weights, values) / weights.shape[1]


@new
def sigmoid(values: np.ndarray) -> np.ndarray:
    return expit(values)


@new
def values_gradient(
    error: np.ndarray, head: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """Loss gradient with respect to the value vectors."""
    back = np.dot(error, head.T) / weights.shape[1]
    return weights.sum(axis=1)[:, :, None] * back[:, None, :]


@new
def queries_gradient(
    error: np.ndarray,
    head: np.ndarray,
    weights: np.ndarray,
    values: np.ndarray,
    keys: np.ndarray,
) -> np.ndarray:
    """Loss gradient with respect to the query vectors (back through the softmax)."""
    back = np.dot(error, head.T) / weights.shape[1]
    on_weights = np.einsum("nd,nsd->ns", back, values)[:, None, :]
    on_scores = weights * (
        on_weights - (weights * on_weights).sum(axis=2, keepdims=True)
    )
    return np.einsum("nts,nsd->ntd", on_scores, keys) / np.sqrt(keys.shape[2])


@new
def weight_gradient(tokens: np.ndarray, gradient: np.ndarray) -> np.ndarray:
    """Gradient of a projection's effective weight from the gradient of its output."""
    return np.einsum("ntd,nte->de", tokens, gradient)


@new
def no_adapter(weight: np.ndarray, down: np.ndarray) -> np.ndarray:
    """The "up" matrix of a new adapter: zeros, so training starts at the frozen model."""
    return np.zeros((weight.shape[0], down.shape[0]))


def run(
    tokens: np.ndarray,
    y: np.ndarray,
    frozen_query: np.ndarray,
    frozen_key: np.ndarray,
    frozen_value: np.ndarray,
    head: np.ndarray,
    initial_query_down: np.ndarray,
    initial_value_down: np.ndarray,
    steps: int,
    rate: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Binary cross-entropy, full-batch gradient descent on the adapters only."""
    [
        error,
        keys,
        probability,
        queries,
        query_down,
        query_gradient,
        query_step,
        query_up,
        step,
        value_down,
        value_gradient,
        value_step,
        value_up,
        values,
        weights,
    ] = (None,) * 15
    query_down = initial_query_down
    value_down = initial_value_down
    query_up = no_adapter(frozen_query, initial_query_down)
    value_up = no_adapter(frozen_value, initial_value_down)
    with persist.Loader(__file__, locals()) as transaction:
        if transaction:
            [
                error,
                keys,
                probability,
                queries,
                query_down,
                query_gradient,
                query_step,
                query_up,
                step,
                value_down,
                value_gradient,
                value_step,
                value_up,
                values,
                weights,
            ] = transaction.move()
        for step in transaction.iterate(range(steps)):  # type: int
            queries = adapted_projection(tokens, frozen_query, query_up, query_down)
            keys = frozen_projection(tokens, frozen_key)
            values = adapted_projection(tokens, frozen_value, value_up, value_down)
            weights = attention(queries, keys)
            probability = sigmoid(np.dot(pooled(weights, values), head))
            error = (probability - y) / tokens.shape[0]
            query_gradient = weight_gradient(
                tokens, queries_gradient(error, head, weights, values, keys)
            )
            value_gradient = weight_gradient(
                tokens, values_gradient(error, head, weights)
            )
            query_step = np.dot(query_gradient, query_down.T)
            value_step = np.dot(value_gradient, value_down.T)
            query_down = query_down - rate * np.dot(query_up.T, query_gradient)
            value_down = value_down - rate * np.dot(value_up.T, value_gradient)
            query_up = query_up - rate * query_step
            value_up = value_up - rate * value_step
            transaction.commit(
                error,
                keys,
                probability,
                queries,
                query_down,
                query_gradient,
                query_step,
                query_up,
                step,
                value_down,
                value_gradient,
                value_step,
                value_up,
                values,
                weights,
            )
    return (query_up, query_down, value_up, value_down)
