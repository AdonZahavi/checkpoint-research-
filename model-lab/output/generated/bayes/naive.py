from checkpoint import persist

"Multinomial Naive Bayes trained on mini-batches, as scikit-learn 1.5.0's\nMultinomialNB.partial_fit trains it: each update adds one batch's word counts per class\nand its class counts. The finished counts give the model (log-probabilities with alpha=1).\n\nState carried between updates: the word counts per class and the class counts.\n"
import numpy as np
from effects import new


@new
def batch_rows(x: np.ndarray, step: int, size: int) -> np.ndarray:
    """Rows of batch `step` (the last batch may be shorter or empty), as a fresh float array."""
    return x[step * size : (step + 1) * size].astype(np.float64)


@new
def batch_targets(
    y: np.ndarray, step: int, size: int, class_count: np.ndarray
) -> np.ndarray:
    """One-hot labels of batch `step` (sklearn's label_binarize, as float64)."""
    labels = y[step * size : (step + 1) * size]
    return (labels[:, None] == np.arange(len(class_count))).astype(np.float64)


@new
def word_totals(targets: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Word counts of the batch per class (sklearn: safe_sparse_dot(Y.T, X))."""
    return targets.T @ rows


@new
def class_totals(targets: np.ndarray) -> np.ndarray:
    """Documents of the batch per class (sklearn: Y.sum(axis=0))."""
    return targets.sum(axis=0)


def run(
    x: np.ndarray,
    y: np.ndarray,
    initial_feature_count: np.ndarray,
    initial_class_count: np.ndarray,
    steps: int,
    size: int,
) -> list[np.ndarray]:
    """One pass over the training rows in `steps` batches of `size` rows."""
    [class_count, feature_count, result, rows, step, targets] = (None,) * 6
    feature_count = initial_feature_count
    class_count = initial_class_count
    with persist.Loader(__file__, locals()) as transaction:
        if transaction:
            [class_count, feature_count, result, rows, step, targets] = (
                transaction.move()
            )
        for step in transaction.iterate(range(steps)):  # type: int
            rows = batch_rows(x, step, size)
            targets = batch_targets(y, step, size, class_count)
            feature_count = feature_count + word_totals(targets, rows)
            class_count = class_count + class_totals(targets)
            transaction.commit(class_count, feature_count, result, rows, step, targets)
    result = list[np.ndarray]()
    result.append(feature_count)
    result.append(class_count)
    return result
