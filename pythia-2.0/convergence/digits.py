"""Handwritten digits: a network with layers of 784, 256, 128 and 10 units, trained with Adam.

235,146 weights, plus Adam's two running averages for each.
"""
import numpy as np
from effects import new


@new
def rows(count: int, batch: int, seed: int, step: int) -> np.ndarray:
    """The rows of this update's batch, a function of the seed and the update number only."""
    return np.random.default_rng([seed, step]).integers(0, count, batch)


@new
def take(array: np.ndarray, index: np.ndarray) -> np.ndarray:
    return array[index]


@new
def layer(values: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.maximum(np.dot(values, w) + b, 0)


@new
def output_error(hidden: np.ndarray, w: np.ndarray, b: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Gradient of the mean cross-entropy with respect to the scores: softmax minus one-hot."""
    scores = np.dot(hidden, w) + b
    scores = np.exp(scores - scores.max(axis=1, keepdims=True))
    scores /= scores.sum(axis=1, keepdims=True)
    scores[np.arange(len(labels)), labels] -= 1
    return scores / np.float32(len(labels))


@new
def back(error: np.ndarray, w: np.ndarray, hidden: np.ndarray) -> np.ndarray:
    return np.dot(error, w.T) * (hidden > 0)


@new
def weight_gradient(values: np.ndarray, error: np.ndarray) -> np.ndarray:
    return np.dot(values.T, error)


@new
def bias_gradient(error: np.ndarray) -> np.ndarray:
    return error.sum(axis=0)


@new
def first_average(m: np.ndarray, gradient: np.ndarray) -> np.ndarray:
    return np.float32(0.9) * m + np.float32(0.1) * gradient


@new
def second_average(v: np.ndarray, gradient: np.ndarray) -> np.ndarray:
    return np.float32(0.999) * v + np.float32(0.001) * gradient * gradient


@new
def adam(m: np.ndarray, v: np.ndarray, step: int, rate: float) -> np.ndarray:
    """Adam's step, with bias correction and the usual constants."""
    m_hat = m / np.float32(1 - 0.9 ** (step + 1))
    v_hat = v / np.float32(1 - 0.999 ** (step + 1))
    return np.float32(rate) * m_hat / (np.sqrt(v_hat) + np.float32(1e-8))


@new
def zeros(like: np.ndarray) -> np.ndarray:
    return np.zeros_like(like)


def run(x: np.ndarray, y: np.ndarray, w1_start: np.ndarray, b1_start: np.ndarray, w2_start: np.ndarray,
        b2_start: np.ndarray, w3_start: np.ndarray, b3_start: np.ndarray, count: int, batch: int, seed: int,
        steps: int, rate: float
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Train the network and return its weights. (Pythia's Locals mode needs this docstring to be here.)"""
    w1 = w1_start
    b1 = b1_start
    w2 = w2_start
    b2 = b2_start
    w3 = w3_start
    b3 = b3_start
    m_w1 = zeros(w1_start)
    v_w1 = zeros(w1_start)
    m_b1 = zeros(b1_start)
    v_b1 = zeros(b1_start)
    m_w2 = zeros(w2_start)
    v_w2 = zeros(w2_start)
    m_b2 = zeros(b2_start)
    v_b2 = zeros(b2_start)
    m_w3 = zeros(w3_start)
    v_w3 = zeros(w3_start)
    m_b3 = zeros(b3_start)
    v_b3 = zeros(b3_start)
    for step in range(steps):  # type: int
        index = rows(count, batch, seed, step)
        inputs = take(x, index)
        labels = take(y, index)
        hidden1 = layer(inputs, w1, b1)
        hidden2 = layer(hidden1, w2, b2)
        error3 = output_error(hidden2, w3, b3, labels)
        error2 = back(error3, w3, hidden2)
        error1 = back(error2, w2, hidden1)
        g_w1 = weight_gradient(inputs, error1)
        g_b1 = bias_gradient(error1)
        g_w2 = weight_gradient(hidden1, error2)
        g_b2 = bias_gradient(error2)
        g_w3 = weight_gradient(hidden2, error3)
        g_b3 = bias_gradient(error3)
        m_w1 = first_average(m_w1, g_w1)
        v_w1 = second_average(v_w1, g_w1)
        m_b1 = first_average(m_b1, g_b1)
        v_b1 = second_average(v_b1, g_b1)
        m_w2 = first_average(m_w2, g_w2)
        v_w2 = second_average(v_w2, g_w2)
        m_b2 = first_average(m_b2, g_b2)
        v_b2 = second_average(v_b2, g_b2)
        m_w3 = first_average(m_w3, g_w3)
        v_w3 = second_average(v_w3, g_w3)
        m_b3 = first_average(m_b3, g_b3)
        v_b3 = second_average(v_b3, g_b3)
        w1 = w1 - adam(m_w1, v_w1, step, rate)
        b1 = b1 - adam(m_b1, v_b1, step, rate)
        w2 = w2 - adam(m_w2, v_w2, step, rate)
        b2 = b2 - adam(m_b2, v_b2, step, rate)
        w3 = w3 - adam(m_w3, v_w3, step, rate)
        b3 = b3 - adam(m_b3, v_b3, step, rate)
    return w1, b1, w2, b2, w3, b3
