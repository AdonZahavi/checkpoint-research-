"""How far behind the uninterrupted run (which is also the original Pythia's recovery) each restart is.

The gap in loss is averaged over the updates after the restart, and turned into updates by dividing by how
much loss the uninterrupted run removes per update there. The interval resamples the training seeds.
"""
import json
import sys
from collections import defaultdict

import numpy as np

EACH = 10


def main(path):
    data = json.load(open(path))
    group = defaultdict(lambda: defaultdict(list))
    for r in data["restarts"]:
        gap = np.array(r["after"]) - r["uninterrupted"]
        slope = -np.polyfit(np.arange(len(gap)) * EACH, r["uninterrupted"], 1)[0]
        group[r["task"], r["gap"], r["method"]][r["seed"]].append(
            [gap[0], gap[:11].mean(), gap.mean(), slope, 100 * (r["accuracy"] - r["uninterrupted_accuracy"])])
    rng = np.random.default_rng(0)
    print("task gap method | loss gap at restart, first 100, all 250 | updates behind: first 100, all 250 [95%] | accuracy points")
    for key, seeds in sorted(group.items()):
        x = np.array([np.mean(v, axis=0) for v in seeds.values()])
        m = x.mean(axis=0)
        boot = x[rng.integers(len(x), size=(10000, len(x)))].mean(axis=1)
        low, high = np.percentile(boot[:, 2] / boot[:, 3], [2.5, 97.5])
        print(*key, "|", *m[:3].round(5), "|", round(m[1] / m[3], 1), round(m[2] / m[3], 1),
              f"[{low:.1f}, {high:.1f}]", "|", m[4].round(3))


if __name__ == "__main__":
    main(sys.argv[1])
