"""Quick probe: does Pythia accept tree.py, what does it save, and is the tree identical to scikit-learn's?"""
from pathlib import Path

import numpy as np
from instrument import generate_instrumented_file_text
from sklearn.tree import DecisionTreeClassifier

import tree
from cases import make_case

for mode in ("analyze", "naive"):
    code = generate_instrumented_file_text(mode, Path(tree.__file__), "run")
    start = code.index("transaction.commit(")
    print(mode, "saves:", " ".join(code[start:code.index(")", start) + 1].split()))

for dataset in ("256", "2048", "8192", "real"):
    for seed in (11, 29, 47):
        (x, y, _, _, depth), xt, yt = make_case("forest", dataset, seed, 1)
        d = x.shape[1]
        splitter = np.concatenate((np.arange(d), np.zeros(d),
                                   [np.random.RandomState(seed).randint(0, tree.RAND_R_MAX)])).astype(float)
        ours = tree.run(x, y, splitter, 127, 6)[0]
        t = DecisionTreeClassifier(max_depth=6, random_state=seed).fit(x, y).tree_
        k = t.node_count
        internal = t.children_left >= 0
        same = (k == int((ours[:, 4] >= 0).sum())
                and np.array_equal(ours[:k, 0], t.children_left) and np.array_equal(ours[:k, 1], t.children_right)
                and np.array_equal(ours[:k, 2][internal], t.feature[internal])
                and np.array_equal(ours[:k, 3][internal], t.threshold[internal]))
        value_diff = float(np.max(np.abs(ours[:k, 4] - t.value[:, 0, 1])))
        print(dataset, seed, "nodes", k, "structure identical" if same else "DIFFERENT", "max value diff", value_diff)
