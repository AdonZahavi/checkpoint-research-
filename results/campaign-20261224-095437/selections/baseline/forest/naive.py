from checkpoint import persist
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from effects import new


@new
def fit_tree(
    x: np.ndarray, y: np.ndarray, seeds: np.ndarray, step: int, depth: int
) -> np.ndarray:
    """Build one CART tree; return a fresh numeric table of nodes."""
    seed = int(seeds[step])
    rows = len(y)
    draws = np.random.RandomState(seed).randint(0, rows, rows)
    tree = DecisionTreeClassifier(
        max_depth=depth, max_features="sqrt", random_state=seed
    )
    tree.fit(x, y, sample_weight=np.bincount(draws, minlength=rows))
    nodes = tree.tree_
    return np.column_stack(
        (
            nodes.children_left,
            nodes.children_right,
            nodes.feature,
            nodes.threshold,
            nodes.value[:, 0, 1],
        )
    )


def run(
    x: np.ndarray, y: np.ndarray, seeds: np.ndarray, steps: int, depth: int
) -> list[np.ndarray]:
    """Train a bootstrap forest with random candidate features at every split."""
    [step, tree, trees] = (None,) * 3
    trees = list[np.ndarray]()
    with persist.Loader(__file__, locals()) as transaction:
        if transaction:
            [step, tree, trees] = transaction.move()
        for step in transaction.iterate(range(steps)):  # type: int
            tree = fit_tree(x, y, seeds, step, depth)
            trees.append(tree)
            transaction.commit(step, tree, trees)
    return trees
