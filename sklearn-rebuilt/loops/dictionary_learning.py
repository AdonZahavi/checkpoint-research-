import numpy as np
from sklearn.decomposition import _dict_learning as original


def new(f):
    return f


@new
def part(parts: tuple, index: int) -> np.ndarray:
    return parts[index]


@new
def start(X: np.ndarray, n_components: int) -> tuple:
    """The original lines before the loop, without given starting values."""
    code, S, dictionary = original.linalg.svd(X, full_matrices=False)
    code, dictionary = original.svd_flip(code, dictionary)
    dictionary = S[:, np.newaxis] * dictionary
    r = len(dictionary)
    if n_components <= r:
        code = code[:, :n_components]
        dictionary = dictionary[:n_components, :]
    else:
        code = np.c_[code, np.zeros((len(code), n_components - r))]
        dictionary = np.r_[dictionary, np.zeros((n_components - r, dictionary.shape[1]))]
    return code, np.asfortranarray(dictionary)


@new
def sparse_encode(X: np.ndarray, dictionary: np.ndarray, code: np.ndarray, method: str, alpha: float,
                  positive_code: bool, method_max_iter: int) -> np.ndarray:
    return original.sparse_encode(X, dictionary, algorithm=method, alpha=alpha, init=code, n_jobs=None,
                                  positive=positive_code, max_iter=method_max_iter, verbose=False)


# Changes the dictionary, the code and the random generator in place. Pythia has no note for that, so
# all three are also returned and assigned. The generator is passed as its state, a tuple.
@new
def _update_dict(dictionary: np.ndarray, X: np.ndarray, code: np.ndarray, random: tuple, positive: bool) -> tuple:
    random_state = np.random.RandomState()
    random_state.set_state(random)
    original._update_dict(dictionary, X, code, verbose=False, random_state=random_state, positive=positive)
    return dictionary, code, random_state.get_state()


@new
def generator_state(parts: tuple) -> tuple:
    return parts[2]


def total_cost(X: np.ndarray, code: np.ndarray, dictionary: np.ndarray, alpha: float) -> float:
    return 0.5 * np.sum((X - code @ dictionary) ** 2) + alpha * np.sum(np.abs(code))


def _dict_learning(
    X: np.ndarray, n_components: int, alpha: float, max_iter: int, tol: float, method: str, random: tuple,
    positive_dict: bool, positive_code: bool, method_max_iter: int
) -> tuple:
    """Main dictionary learning algorithm"""
    parts = start(X, n_components)
    code = part(parts, 0)
    dictionary = part(parts, 1)
    errors = list[float]()
    previous_cost = 0.0

    for ii in range(max_iter):  # type: int
        # Update code
        code = sparse_encode(X, dictionary, code, method, alpha, positive_code, method_max_iter)

        # Update dictionary
        parts = _update_dict(dictionary, X, code, random, positive_dict)
        dictionary = part(parts, 0)
        code = part(parts, 1)
        random = generator_state(parts)

        # Cost function
        current_cost = total_cost(X, code, dictionary, alpha)
        errors.append(current_cost)

        if ii > 0:
            dE = previous_cost - current_cost
            if dE < tol * current_cost:
                break
        previous_cost = current_cost

    return code, dictionary, errors, ii + 1
