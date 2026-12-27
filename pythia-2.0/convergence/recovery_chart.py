"""Training loss after a crash: the original Pythia and Pythia 2.0 without a minimum. Needs matplotlib.

The original restores the exact state, so its curve is the run without a crash.
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAMES = {"digits": "Handwritten digits", "text": "Shakespeare text"}


def main(path, out):
    restarts = [r for r in json.load(open(path))["restarts"] if r["decay"] and r["method"] == "limit 1e-05"]
    figure, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True, sharey="row")
    x = np.arange(0, 251, 10)
    for row, task in enumerate(NAMES):
        for third, when in enumerate(("early", "midway", "late")):
            some = [r for r in restarts if r["task"] == task and min(2, int(3 * r["crash"] / 5750)) == third]
            exact, two = (np.mean([r[k] for r in some], axis=0) for k in ("uninterrupted", "after"))
            print(task, when, len(some), exact[[0, 5, 10, 25]].round(4), two[[0, 5, 10, 25]].round(4),
                  "accuracy", *(round(100 * np.mean([r[k] for r in some]), 2) for k in ("uninterrupted_accuracy", "accuracy")))
            axis = axes[row, third]
            axis.plot(x, exact, color="#2B7A78", lw=4, alpha=0.55, label="Original Pythia")
            axis.plot(x, two, color="#A3308A", lw=2, label="New Pythia 2.0")
            axis.set_title(f"{NAMES[task]}, {when} crash", loc="left", fontsize=12)
            axis.grid(axis="y", color="#E3E5EC")
            axis.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylim(0, 0.12)
    axes[1, 0].set_ylim(1.5, 2.2)
    axes[0, 0].legend(frameon=False, fontsize=11, loc="lower left")
    for axis in axes[1]:
        axis.set_xlabel("Updates after the crash")
    for axis in axes[:, 0]:
        axis.set_ylabel("Training loss (lower is better)")
    figure.suptitle("Training loss after a crash (average of 6 crashes per chart)", x=0.01, ha="left", fontsize=14)
    figure.tight_layout()
    figure.savefig(out, dpi=170)


if __name__ == "__main__":
    main(*sys.argv[1:])
