"""Tables and charts for three_ways.py. Needs matplotlib.

    three_ways_charts.py results/three_ways.json results/three_ways_cost.json OUT_FOLDER
"""
import json
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"Original Pythia": "#257de0", "Locals": "#f47230", "Pythia 2.0": "#00b894"}
TASKS, SIZES = {"digits": "Digits", "text": "Text"}, ("small", "medium", "large")
INK, SOFT = "#222222", "#666666"
REFERENCE = "2.0, no crash"
WIDTH = 100  # updates averaged into one point


def panels(title, height=6.6, **share):
    figure, axes = plt.subplots(2, 3, figsize=(13, height), sharex=True, **share)
    figure.suptitle(title, x=0.01, ha="left", fontsize=14, color=INK)
    for axis in axes.flat:
        axis.grid(axis="y", color="#E6E6E6", lw=0.8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(colors=SOFT)
    return figure, axes


def close(figure, axes, path, ylabel, xlabel):
    for axis in axes[1]:
        axis.set_xlabel(xlabel, color=SOFT)
    for axis in axes[:, 0]:
        axis.set_ylabel(ylabel, color=SOFT)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper right", ncols=4, frameon=False, fontsize=11)
    figure.tight_layout()
    figure.savefig(path, dpi=170)
    plt.close(figure)


def main(trained, costs, folder):
    rows, costs = json.load(open(trained)), json.load(open(costs))
    folder = Path(folder)
    cells = [(t, s) for t in TASKS for s in SIZES]
    count = {(r["task"], r["size"]): r["weights"] for r in rows}
    name = {c: f"{TASKS[c[0]]}, {c[1]} ({count[c]:,} weights)" for c in cells}

    def pick(cell, method):
        return [r for r in rows if (r["task"], r["size"], r["method"]) == (*cell, method)]

    def cost(cell, method, what="seconds"):
        return statistics.median(r[what] for r in costs if (r["task"], r["size"], r["method"]) == (*cell, method))

    size = {}
    print("| Network | Weights | Locals (bytes) | Original (bytes) | 2.0 (bytes) | Locals / 2.0 | Original / 2.0 |"
          " Saved against the original |\n|" + " --- |" * 8)
    for c in cells:
        for m in ("Locals", "Original Pythia"):
            size[c, m] = cost(c, m, "bytes_per_checkpoint")
        size[c, "Pythia 2.0"] = statistics.mean(statistics.mean(r["written"]) for r in pick(c, REFERENCE))
        a, b, two = (size[c, m] for m in ("Locals", "Original Pythia", "Pythia 2.0"))
        print(f"| {TASKS[c[0]]}, {c[1]} | {count[c]:,} | {a:,.0f} | {b:,.0f} | {two:,.0f} | {a / two:.2f}× |"
              f" {b / two:.2f}× | {100 * (1 - two / b):.2f}% |")
    print("\n| Network | No checkpoints (ms) | Locals | Original | Original, every 10th | 2.0 |\n|" + " --- |" * 6)
    for c in cells:
        print(f"| {TASKS[c[0]]}, {c[1]} | " + " | ".join(f"{1000 * cost(c, m):.1f}" for m in (
            "No checkpoints", "Locals", "Original Pythia", "Original, every 10th", "Pythia 2.0")) + " |")
    print("\n| Network | Trainings | Loss: no crash | Loss: Locals and original | Loss: 2.0 |"
          " Accuracy: no crash | Accuracy: 2.0 |\n|" + " --- |" * 7)
    for c in cells:
        base = {r["seed"]: r for r in pick(c, REFERENCE)}
        exact = [r["different_weights"] for m in ("Locals", "Original Pythia") for r in pick(c, m)]
        two = pick(c, "Pythia 2.0")
        assert {r["seed"] for r in two} == set(base)
        mean = lambda some, k: statistics.mean(r[k] for r in some)
        print(f"| {TASKS[c[0]]}, {c[1]} | {len(two)} | {mean(base.values(), 'final_loss'):.4f} |"
              f" {'identical' if exact and not any(exact) else 'not run' if not exact else 'DIFFERENT'} |"
              f" {mean(two, 'final_loss'):.4f} | {100 * mean(base.values(), 'final_accuracy'):.2f}% |"
              f" {100 * mean(two, 'final_accuracy'):.2f}% |")

    figure, axes = panels("Bytes written per update during training (log scale)", sharey=True)
    for axis, c in zip(axes.flat, cells):
        written = np.mean([r["written"] for r in pick(c, REFERENCE)], axis=0).reshape(-1, WIDTH).mean(axis=1)
        x = np.arange(len(written)) * WIDTH + WIDTH / 2
        for m in ("Locals", "Original Pythia"):
            axis.plot(x, np.full(len(x), size[c, m]), color=COLORS[m], lw=2, label=m)
        axis.plot(x, written, color=COLORS["Pythia 2.0"], lw=2, label="Pythia 2.0")
        axis.set_yscale("log")
        axis.set_title(name[c], loc="left", fontsize=11, color=INK)
    close(figure, axes, folder / "bytes.png", "bytes", "update")

    figure, axes = panels("Training loss with six crashes (dotted lines)", sharey="row")
    for axis, c in zip(axes.flat, cells):
        two = next(r for r in pick(c, "Pythia 2.0") if r["seed"] == 11)
        exact = next(r for r in pick(c, REFERENCE) if r["seed"] == 11)
        for crash in two["crashes"]:
            axis.axvline(crash, color="#BBBBBB", ls=":", lw=1)
        axis.plot(*zip(*exact["curve"]), color=COLORS["Original Pythia"], lw=4, alpha=0.5,
                  label="Original Pythia and Locals (same as no crash)")
        axis.plot(*zip(*two["curve"]), color=COLORS["Pythia 2.0"], lw=1.5, label="Pythia 2.0")
        axis.set_yscale("log")
        axis.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        axis.yaxis.set_minor_formatter(matplotlib.ticker.FormatStrFormatter("%g") if c[0] == "text"
                                       else matplotlib.ticker.NullFormatter())
        axis.set_title(name[c], loc="left", fontsize=11, color=INK)
    close(figure, axes, folder / "convergence.png", "training loss", "update")

    figure, axis = plt.subplots(figsize=(11, 4.6))
    for k, m in enumerate(("Locals", "Original Pythia", "Pythia 2.0")):
        added = [1000 * (cost(c, m) - cost(c, "No checkpoints")) for c in cells]
        bars = axis.bar(np.arange(6) + 0.27 * (k - 1), added, 0.25, color=COLORS[m], label=m)
        axis.bar_label(bars, [f"{v:.1f}" for v in added], fontsize=9, color=INK, padding=2)
    axis.set_xticks(range(6), [f"{TASKS[t]}, {s}" for t, s in cells])
    axis.grid(axis="y", color="#E6E6E6", lw=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(colors=SOFT)
    axis.set_ylabel("ms", color=SOFT)
    axis.set_title("Time that checkpoints add to each update", loc="left", fontsize=14, color=INK)
    axis.legend(frameon=False, ncols=3, loc="upper left")
    axis.margins(y=0.25)
    figure.tight_layout()
    figure.savefig(folder / "time.png", dpi=170)


if __name__ == "__main__":
    main(*sys.argv[1:])
