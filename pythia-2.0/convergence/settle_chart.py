"""A chart of the data written while training converges, from results/settle.json. Needs matplotlib."""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LINES = {"current": ("2.0 before: 10% minimum", "#8A8FA3"), "limit 1e-05": ("2.0 now: no minimum", "#A3308A")}


def main(path, out):
    runs = json.load(open(path))["runs"]
    figure, axes = plt.subplots(2, 2, figsize=(11, 6.6), sharex=True, sharey=True)
    for row, (decay, rate) in enumerate(((True, "decreasing learning rate"), (False, "constant learning rate"))):
        for column, task in enumerate(("digits", "text")):
            axis = axes[row, column]
            axis.axhline(50, color="#2B7A78", lw=1.5, ls="--")
            axis.text(6000, 51.5, "Original, every 2nd update", color="#2B7A78", ha="right", fontsize=10)
            for name, (label, color) in LINES.items():
                share = 100 * np.mean([r["share"][name] for r in runs if (r["task"], r["decay"]) == (task, decay)], axis=0)
                x = (np.arange(len(share)) + 0.5) * 6000 / len(share)
                axis.plot(x, share, color=color, lw=2.5, label=label)
                axis.annotate(f"{share[-1]:.0f}%", (x[-1], share[-1]), (6, -3), textcoords="offset points",
                              color=color, fontsize=11, fontweight="bold", annotation_clip=False)
            axis.set_title(f"{task.capitalize()}, {rate}", loc="left", fontsize=12)
            axis.set_ylim(0, 60)
            axis.set_xlim(0, 6000)
            axis.grid(axis="y", color="#E3E5EC")
            axis.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False, loc="upper left", bbox_to_anchor=(0.25, 0.82), fontsize=10)
    for axis in axes[1]:
        axis.set_xlabel("Training update")
    for axis in axes[:, 0]:
        axis.set_ylabel("Data written (%)")
    figure.suptitle("Data written per update, compared with saving everything (100%)", x=0.01, ha="left", fontsize=14)
    figure.tight_layout()
    figure.savefig(out, dpi=170)


if __name__ == "__main__":
    main(*sys.argv[1:])
