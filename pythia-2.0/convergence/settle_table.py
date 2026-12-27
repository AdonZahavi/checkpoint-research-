"""Tables from settle.py: data written over training, and how far behind each restart is."""
import json
import sys
from collections import defaultdict

import numpy as np

EACH = 10


def main(path):
    data = json.load(open(path))
    steps = 6000
    shares, slopes = defaultdict(list), {}
    for run in data["runs"]:
        curve = np.array(run["curve"])
        slopes[run["task"], run["decay"], run["seed"]] = curve
        for name, share in run["share"].items():
            shares[run["task"], run["decay"], name].append(share)
    print("share of the model written, by sixths of training | whole run")
    for key, rows in shares.items():
        mean = np.mean(rows, axis=0)
        print(*key, "|", *(mean.reshape(6, -1).mean(axis=1) * 100).round(1), "|", (mean.mean() * 100).round(1))
    print("restarts: |loss change| at recovery x1000 | loss gap over 250 updates x1000 [min, max of seeds] | "
          "updates behind | accuracy points | by phase")
    groups = defaultdict(lambda: defaultdict(list))
    for r in data["restarts"]:
        gap = np.array(r["after"]) - r["uninterrupted"]
        slope = -np.polyfit(np.arange(len(gap)) * EACH, r["uninterrupted"], 1)[0]
        phase = min(2, int(3 * r["crash"] / (steps - 250)))
        row = [abs(gap[0]), gap.mean(), slope, 100 * (r["accuracy"] - r["uninterrupted_accuracy"]), gap[0]]
        for g in ("all", r["kind"], f"phase {phase + 1}"):
            groups[r["task"], r["decay"], r["method"], g][r["seed"]].append(row)
    for key, seeds in sorted(groups.items(), key=str):
        x = np.array([np.mean(v, axis=0) for v in seeds.values()])
        m = x.mean(axis=0)
        print(*key, "|", (1000 * m[0]).round(2), "|", (1000 * m[1]).round(2),
              (1000 * x[:, 1].min()).round(2), (1000 * x[:, 1].max()).round(2), "|", (m[1] / m[2]).round(1),
              "|", m[3].round(3), "| signed at recovery", (1000 * m[4]).round(2))


if __name__ == "__main__":
    main(sys.argv[1])
