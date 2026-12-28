# Pythia 2.0 prototype

A first prototype of probabilistic checkpoints for models trained with gradients. It is separate from the original
Pythia, which it calls unchanged, and from Pythia 1.5, whose code it does not use.

**Read [RESULTS.md](RESULTS.md) first.** After a crash in the middle, 2.0 usually returns a close model, not the identical
one. An exact checkpoint every second update wrote less and returned the identical model.

## How it works

1. **Choose the variables.** The original Pythia's static analysis decides what a restart needs.
2. **Split them.** The programmer lists which of those are weights. Everything else is saved exactly at every checkpoint.
   `transform.candidates` suggests weights by looking for `w = w - ...`. It is only a suggestion, because a countdown or a
   residual looks the same and training does not repair those.
3. **Give every weight its own probability.** Every 10 checkpoints, all weights are saved and each probability is
   recalculated from how far the weight moved in the latest update. With plain gradient descent that is the learning rate
   times the gradient. A weight that moves 1% or more of its array's typical size gets 90%. One that does not move gets 10%.
4. **Draw.** At each checkpoint, each weight is saved with its probability. A skipped weight keeps its last saved value.
5. **Finish exactly.** The last checkpoint saves everything. If the end of the loop is not known in advance, every
   checkpoint does. A marked loop containing `break` or `return` is refused.

A restart says whether it is exact or approximate, how many weights are old, and how old the oldest is.

## Files

| Path | Purpose |
| --- | --- |
| `pythia2/choose.py` | The probabilities, and the simpler rules used for comparison |
| `pythia2/journal.py` | The checkpoint file: a full record, then partial records with checksums |
| `pythia2/persist.py` | Saving and restarting |
| `pythia2/blocks.py` | A cheaper runtime: one probability per block of weights, one copy of the model on disk |
| `pythia2/transform.py` | Calls the original Pythia and connects its output to the 2.0 runtime |
| `experiment/` | The comparison, crash and timing experiments |
| `convergence/` | Two larger networks: training after a crash, and the cost of a checkpoint |

## Run it

Python 3.12, `numpy==1.26.4 scipy==1.17.1 scikit-learn==1.5.0`, and the original Pythia at commit `7105170` with its
requirements and `make -C scripts snapshot.so`. From this folder:

```sh
export PYTHONPATH=/path/to/pythia:../model-lab OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest tests
python experiment/compare.py results/compare.json
python experiment/table.py crash results/crash.json
python experiment/table.py time results/time.json     # on an otherwise idle machine
python experiment/summarize.py
```

To use blocks, pass `runtime="blocks"` to `instrument`.

A newer rule without a minimum probability is described in [SETTLE.md](SETTLE.md). It needs the blocks runtime and Adam.
[THREE_WAYS.md](THREE_WAYS.md) compares it with Locals and the original Pythia.

Settings are read from the `PYTHIA2` variable, for example `PYTHIA2='{"every": 5}'`.

## Limits

- The seven programs have between 9 and 513 weights. Two networks with Adam have 235,146 and 298,081, see
  [CONVERGENCE.md](CONVERGENCE.md). Nothing larger is tested.
- With single weights, a 2.0 checkpoint is smaller but slower than the original's on those two networks, and it needs more
  memory and storage. The block version removes these costs, see [COST.md](COST.md).
- With single weights, the rule keeps one probability per weight in memory.
- The times and crash tests of the seven programs in RESULTS.md were measured on the first version of the runtime.
- Times come from one cloud machine and are not comparable with the laptop times in the repository's other results.
