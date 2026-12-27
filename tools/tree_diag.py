import numpy as np
from sklearn.tree import DecisionTreeClassifier
import tree
from cases import make_case

def walk(ours, ref, a, b, path, out):
    t = ref.tree_
    leaf_a, leaf_b = ours[a, 0] < 0, t.children_left[b] < 0
    if leaf_a != leaf_b or (not leaf_a and (int(ours[a,2]) != t.feature[b] or ours[a,3] != t.threshold[b])):
        out.append((path, ours[a,2:4].tolist(), (int(t.feature[b]), float(t.threshold[b])), t.n_node_samples[b]))
        return
    if not leaf_a:
        walk(ours, ref, int(ours[a,0]), t.children_left[b], path+"L", out)
        walk(ours, ref, int(ours[a,1]), t.children_right[b], path+"R", out)

for dataset, seed in (("256",11),("2048",11),("real",11)):
    (x, y, _, _, d), xt, yt = make_case("forest", dataset, seed, 1)
    ours = tree.run(x, y, 127, 6)[0]
    ref = DecisionTreeClassifier(max_depth=6, random_state=seed).fit(x, y)
    out = []; walk(ours, ref, 0, 0, "", out)
    print(dataset, seed, "first differences:", out[:3])
    # leaf values for same structure
    leaves = ours[:,0] < 0
