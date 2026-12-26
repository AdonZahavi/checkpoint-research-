# After a crash, does training converge as fast with Pythia 2.0?

Almost. The original Pythia returns the exact model, so its restart follows the uninterrupted training run. A 2.0
restart follows about one update behind it. The lag did not grow over 250 more updates, and test accuracy was the same.

On these networks the lag is too small to matter. The cost of saving matters more, see [COST.md](COST.md).

## The two networks

| | Digits | Text |
| --- | --- | --- |
| Data | MNIST | Shakespeare, next character |
| Weights | 235,146 | 298,081 |
| Optimizer | Adam, both averages saved with their weight | the same |
| Updates | 1,400 | 2,000 |

## Convergence after a crash

Five training runs per network with different seeds, each crashed at six points: two early, two midway and two late.
Every method restarted from its own saved state and trained for 250 more updates on the same batches as the
uninterrupted run. The loss is measured on 2,000 fixed training samples.

"Updates behind" is the average loss gap over those 250 updates, divided by the loss the uninterrupted run removes per
update. Brackets are 95% intervals over the five seeds, which is a small number, so read them as approximate.

| Checkpoint every update | Digits: updates behind | Text: updates behind | Accuracy change, points |
| --- | --- | --- | --- |
| Original Pythia | 0 | 0 | 0 |
| 2.0, probability | 1.3 [0.2, 2.1] | 1.3 [0.7, 2.0] | +0.01, −0.01 |
| 2.0, largest change | −1.0 [−1.4, −0.7] | 0.1 [−0.1, 0.4] | +0.01, −0.01 |

| Checkpoint every 10 updates | Digits: updates behind | Text: updates behind | Accuracy change, points |
| --- | --- | --- | --- |
| Original Pythia | 0 | 0 | 0 |
| 2.0, probability | 0.6 [−0.4, 1.3] | 1.0 [0.4, 1.7] | −0.02, +0.04 |
| 2.0, largest change | −0.1 [−0.7, 0.4] | −0.3 [−0.5, 0.0] | −0.02, +0.02 |

The zeros for the original Pythia follow from exact recovery, which the crash tests in [RESULTS.md](RESULTS.md) check on
the seven smaller programs. They were not measured by killing these two networks. As a control, changing the exact
state by a rounding error moved the result by at most 0.1 updates.

A negative number means slightly lower loss than the uninterrupted run. We have not tested why. It is about one update,
so it is not evidence that 2.0 trains better.

These numbers compare training from the crash point onward. With a checkpoint every 10 updates, every method also
repeats up to 9 updates after a real crash.

## Reproduce

```sh
export PYTHIA2_DATA=/path/to/data                          # the downloaded datasets
python convergence/tasks.py                                # download
python convergence/recover.py results/recover.json         # about 11 minutes on 4 cores
python convergence/catchup.py results/recover.json
```
