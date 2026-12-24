from checkpoint import persist

"One CART classification tree, grown one node per update, as scikit-learn 1.5.0 grows it.\n\nThe loop follows sklearn/tree/_tree.pyx DepthFirstTreeBuilder and the split search follows\nsklearn/tree/_splitter.pyx node_split_best (Gini, best splitter, all features, no missing values).\nState carried between updates: the node table, the rows of every pending node, the stack of\nnodes still waiting to be split, and the splitter (feature order, constant features, and the\nxorshift random state that orders features at each node).\n"
import numpy as np
from effects import new

RAND_R_MAX = 2147483647
FEATURE_THRESHOLD = np.float32(1e-07)
EPSILON = np.finfo("double").eps


def _rand_r(seed):
    """sklearn/utils/_random.pxd our_rand_r: 32-bit xorshift, returns (new seed, draw)."""
    if seed == 0:
        seed = 1
    seed ^= seed << 13 & 4294967295
    seed ^= seed >> 17
    seed ^= seed << 5 & 4294967295
    return (seed, seed % (RAND_R_MAX + 1))


@new
def node_split(
    x: np.ndarray,
    y: np.ndarray,
    rows: np.ndarray,
    splitter: np.ndarray,
    level: int,
    known: int,
    depth: int,
) -> np.ndarray:
    """Decide one node. Returns a fresh vector:
    [feature (-1 for a leaf), threshold, share of class 1, constant features for the children,
     then the splitter state: feature order, constant features, random state]."""
    d = x.shape[1]
    features = splitter[:d].astype(np.intp)
    constants = splitter[d : 2 * d].astype(np.intp)
    seed = int(splitter[2 * d])
    labels = y[rows]
    n = len(rows)
    ones = float(labels.sum())
    share = ones / n
    total = known
    best = [-1.0, -2.0]
    impurity = 1.0 - ((n - ones) * (n - ones) + ones * ones) / (float(n) * float(n))
    if not (level >= depth or n < 2 or impurity <= EPSILON):
        values = x[rows].astype(np.float32)
        best_proxy = -np.inf
        f_i, visited, found, drawn = (d, 0, 0, 0)
        while f_i > total and (visited < d or visited <= found + drawn):
            visited += 1
            seed, draw = _rand_r(seed)
            f_j = drawn + draw % (f_i - found - drawn)
            if f_j < known:
                features[drawn], features[f_j] = (features[f_j], features[drawn])
                drawn += 1
                continue
            f_j += found
            column = values[:, features[f_j]]
            order = np.argsort(column, kind="stable")
            sorted_values = column[order]
            if sorted_values[-1] <= sorted_values[0] + FEATURE_THRESHOLD:
                features[f_j], features[total] = (features[total], features[f_j])
                found += 1
                total += 1
                continue
            f_i -= 1
            features[f_i], features[f_j] = (features[f_j], features[f_i])
            left_n = np.arange(1, n, dtype=np.float64)
            left_ones = np.cumsum(labels[order])[:-1].astype(np.float64)
            left_zeros = left_n - left_ones
            right_n = n - left_n
            right_ones = ones - left_ones
            right_zeros = right_n - right_ones
            left_gini = 1.0 - (left_zeros * left_zeros + left_ones * left_ones) / (
                left_n * left_n
            )
            right_gini = 1.0 - (right_zeros * right_zeros + right_ones * right_ones) / (
                right_n * right_n
            )
            proxy = -right_n * right_gini - left_n * left_gini
            valid = sorted_values[1:] > sorted_values[:-1] + FEATURE_THRESHOLD
            proxy[~valid] = -np.inf
            p = int(np.argmax(proxy))
            if proxy[p] > best_proxy:
                best_proxy = proxy[p]
                low, high = (sorted_values[p], sorted_values[p + 1])
                threshold = low / 2.0 + high / 2.0
                if threshold == high or np.isinf(threshold):
                    threshold = float(low)
                best = [float(features[f_i]), float(threshold)]
        features[:known] = constants[:known]
        constants[known : known + found] = features[known : known + found]
    return np.concatenate(
        (
            np.array([best[0], best[1], share, float(total)]),
            features.astype(np.float64),
            constants.astype(np.float64),
            np.array([float(seed)]),
        )
    )


def constant_count(packed: np.ndarray) -> int:
    """Constant features the children inherit (a plain int, so nothing to allocate)."""
    return int(packed[3])


@new
def splitter_state(packed: np.ndarray) -> np.ndarray:
    """The splitter part of node_split's result, as its own array."""
    return packed[4:].copy()


@new
def side(x: np.ndarray, rows: np.ndarray, packed: np.ndarray, left: int) -> np.ndarray:
    """Rows that go left (left=1) or right (left=0) of the split, in sklearn's float32."""
    goes_left = x[rows, int(packed[0])].astype(np.float32) <= packed[1]
    return rows[goes_left] if left else rows[~goes_left]


@new
def empty_table(slots: int) -> np.ndarray:
    """Node table: left child, right child, feature, threshold, share of class 1; -1 = none."""
    return np.full((slots, 5), -1.0)


@new
def all_rows(y: np.ndarray) -> np.ndarray:
    """Indices of every training row: the root node holds them all."""
    return np.arange(len(y))


def run(
    x: np.ndarray, y: np.ndarray, initial_splitter: np.ndarray, slots: int, depth: int
) -> list[np.ndarray]:
    """Grow one tree depth-first, one node per update. A tree of this depth has at most
    `slots` nodes, so updates after the last node do nothing.

    Each pending node (an "entry") has its rows, depth, parent, side and known constant features.
    """
    [
        count,
        entry,
        known,
        left,
        levels,
        members,
        node,
        packed,
        parents,
        pending,
        result,
        sides,
        slot,
        splitter,
        stack,
        step,
        table,
        top,
    ] = (None,) * 18
    table = empty_table(slots)
    members = list[np.ndarray]()
    members.append(all_rows(y))
    levels = list[int]()
    levels.append(0)
    parents = list[int]()
    parents.append(-1)
    sides = list[int]()
    sides.append(0)
    known = list[int]()
    known.append(0)
    stack = list[int]()
    for slot in range(slots):
        stack.append(0)
    splitter = initial_splitter
    top = 1
    pending = 1
    count = 0
    with persist.Loader(__file__, locals()) as transaction:
        if transaction:
            [
                count,
                entry,
                known,
                left,
                levels,
                members,
                node,
                packed,
                parents,
                pending,
                result,
                sides,
                slot,
                splitter,
                stack,
                step,
                table,
                top,
            ] = transaction.move()
        for step in transaction.iterate(range(slots)):  # type: int
            if top > 0:
                top = top + -1
                entry = stack[top]
                node = count
                count = count + 1
                if parents[entry] >= 0:
                    if sides[entry] > 0:
                        table[parents[entry], 0] = node
                    else:
                        table[parents[entry], 1] = node
                packed = node_split(
                    x, y, members[entry], splitter, levels[entry], known[entry], depth
                )
                splitter = splitter_state(packed)
                table[node, 4] = packed[2]
                if packed[0] >= 0:
                    table[node, 2] = packed[0]
                    table[node, 3] = packed[1]
                    for left in range(2):
                        members.append(side(x, members[entry], packed, left))
                        levels.append(levels[entry] + 1)
                        parents.append(node)
                        sides.append(left)
                        known.append(constant_count(packed))
                        stack[top] = pending
                        top = top + 1
                        pending = pending + 1
            transaction.commit(
                count,
                entry,
                known,
                left,
                levels,
                members,
                node,
                packed,
                parents,
                pending,
                result,
                sides,
                slot,
                splitter,
                stack,
                step,
                table,
                top,
            )
    result = list[np.ndarray]()
    result.append(table)
    return result
