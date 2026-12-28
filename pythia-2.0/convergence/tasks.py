"""Data, starting weights and evaluation for the two larger networks."""
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1] / "model-lab"), str(HERE.parent / "experiment")]
DATA = Path(os.environ.get("PYTHIA2_DATA", HERE / "data"))
SOURCES = {"mnist.npz": "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz",
           "shakespeare.txt": "https://storage.googleapis.com/download.tensorflow.org/data/shakespeare.txt"}
WEIGHTS = {"digits": ("w1", "b1", "w2", "b2", "w3", "b3"), "text": ("table", "w1", "b1", "w2", "b2")}
STEPS = {"digits": 1400, "text": 2000}
HIDDEN = {"digits": (256, 128), "text": (512,)}  # units in the hidden layers
SIZES = {"small": {"digits": (64, 32), "text": (128,)}, "medium": dict(HIDDEN),
         "large": {"digits": (1024, 512), "text": (2048,)}}


def marks(task):
    """Each weight is saved together with its two Adam averages."""
    return {w: [f"m_{w}", f"v_{w}"] for w in WEIGHTS[task]}


def source(task, decay, folder):
    """The program, or a copy of it whose learning rate falls to zero along half a cosine."""
    path = HERE / (task + ".py")
    if not decay:
        return path
    text = path.read_text().replace(", step, rate)\n", ", step, falling(rate, step, steps))\n")
    text = text.replace("def run(", "@new\ndef falling(rate: float, step: int, steps: int) -> float:\n"
                        "    return rate * 0.5 * (1 + float(np.cos(np.pi * step / steps)))\n\n\ndef run(")
    copy = Path(folder) / (task + "_falling.py")
    copy.write_text(text)
    return copy


def start(rng, inputs, outputs):
    return (rng.normal(0, np.sqrt(2 / inputs), (inputs, outputs)).astype(np.float32),
            np.zeros(outputs, np.float32))


def load(task, seed):
    """(arguments of run, loss on a fixed training sample, held-out accuracy); the last two
    take the weights in the order of WEIGHTS."""
    rng = np.random.default_rng(seed)
    if task == "digits":
        with np.load(DATA / "mnist.npz") as d:
            x, xt = (d[k].reshape(-1, 784).astype(np.float32) / 255 for k in ("x_train", "x_test"))
            y, yt = d["y_train"].astype(np.int64), d["y_test"].astype(np.int64)
        one, two = HIDDEN[task]
        args = (x, y, *start(rng, 784, one), *start(rng, one, two), *start(rng, two, 10),
                len(x), 128, seed, STEPS[task], 0.001)

        def scores(weights, inputs):
            w1, b1, w2, b2, w3, b3 = weights
            return np.maximum(np.maximum(inputs @ w1 + b1, 0) @ w2 + b2, 0) @ w3 + b3
        sample, held = (x[:2000], y[:2000]), (xt, yt)
    else:
        letters = (DATA / "shakespeare.txt").read_text()
        code = {c: i for i, c in enumerate(sorted(set(letters)))}
        text = np.array([code[c] for c in letters], dtype=np.int64)
        cut = int(0.9 * len(text))
        table = rng.normal(0, 1, (len(code), 32)).astype(np.float32)
        units, = HIDDEN[task]
        args = (text[:cut], table, *start(rng, 512, units), *start(rng, units, len(code)),
                cut - 16, 256, seed, STEPS[task], 0.001)

        def scores(weights, inputs):
            table, w1, b1, w2, b2 = weights
            return np.maximum(table[inputs].reshape(len(inputs), -1) @ w1 + b1, 0) @ w2 + b2

        def windows(part, count):
            at = np.linspace(0, len(part) - 17, count).astype(int)
            return part[at[:, None] + np.arange(16)], part[at + 16]
        sample, held = windows(text[:cut], 2000), windows(text[cut:], 10000)

    def loss(weights):
        s = scores(weights, sample[0]).astype(np.float64)
        s -= s.max(axis=1, keepdims=True)
        return float(np.mean(np.log(np.exp(s).sum(axis=1)) - s[np.arange(len(s)), sample[1]]))

    def accuracy(weights):
        return float(np.mean(scores(weights, held[0]).argmax(axis=1) == held[1]))
    return args, loss, accuracy


if __name__ == "__main__":
    import urllib.request
    DATA.mkdir(exist_ok=True)
    for name, url in SOURCES.items():
        urllib.request.urlretrieve(url, DATA / name)
