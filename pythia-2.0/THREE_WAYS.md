# Locals, the original Pythia and Pythia 2.0

Two networks trained with Adam, each in three sizes: digits (which digit is in a picture) and text (the next character of
Shakespeare). "2.0" is always the newest rule: no minimum probability, blocks of 1,024 weights, recalculation every 100
updates. It needs Adam, so it is not measured on the seven smaller programs. Their table in [RESULTS.md](RESULTS.md) is
from the first version of 2.0 and must not be combined with this one.

## Data written

Average bytes per update. For 2.0, all 6,000 updates of a training whose learning rate falls to zero, including the full
saves. With a constant rate 2.0 writes more, see [SETTLE.md](SETTLE.md).

| Network | Weights | Locals (bytes) | Original (bytes) | 2.0 (bytes) | Locals / 2.0 | Original / 2.0 | Saved against the original |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Digits, small | 52,650 | 1,350,366 | 632,462 | 19,591 | 68.93× | 32.28× | 96.90% |
| Digits, medium | 235,146 | 4,565,300 | 2,822,450 | 57,287 | 79.69× | 49.27× | 97.97% |
| Digits, large | 1,333,770 | 23,322,946 | 16,005,947 | 267,729 | 87.11× | 59.78× | 98.33% |
| Text, small | 76,129 | 2,108,913 | 914,135 | 145,647 | 14.48× | 6.28× | 84.07% |
| Text, medium | 298,081 | 6,446,627 | 3,577,595 | 550,008 | 11.72× | 6.50× | 84.63% |
| Text, large | 1,185,889 | 23,797,283 | 14,231,291 | 2,054,539 | 11.58× | 6.93× | 85.56% |

![Bytes per update](results/three_ways/bytes.png)

Each point is the average of 100 updates. The rise at the end is the last checkpoint, which saves everything.

## Speed

Milliseconds per update, median of three runs, updates 100 to 300, early in training when 2.0 writes a lot. The two large
networks vary by a few milliseconds between runs, so their differences below about 5 ms mean little.

| Network | No checkpoints (ms) | Locals | Original | Original, every 10th | 2.0 |
| --- | --- | --- | --- | --- | --- |
| Digits, small | 1.9 | 5.7 | 4.7 | 2.1 | 2.8 |
| Digits, medium | 6.1 | 16.2 | 13.4 | 7.0 | 8.0 |
| Digits, large | 45.1 | 83.9 | 67.7 | 47.6 | 46.3 |
| Text, small | 5.8 | 12.1 | 9.6 | 6.4 | 7.5 |
| Text, medium | 19.5 | 33.2 | 30.3 | 21.8 | 23.6 |
| Text, large | 80.1 | 116.9 | 99.1 | 78.7 | 82.5 |

![Time added by checkpoints](results/three_ways/time.png)

## Convergence with crashes

Each training is killed six times with SIGKILL and restarted from disk. "Identical" means every final weight equals the
training without a crash. Checked with one training per network. For the large networks this check was not run.

| Network | Trainings | Loss: no crash | Loss: Locals and original | Loss: 2.0 | Accuracy: no crash | Accuracy: 2.0 |
| --- | --- | --- | --- | --- | --- | --- |
| Digits, small | 3 | 0.0574 | identical | 0.0589 | 97.33% | 97.36% |
| Digits, medium | 3 | 0.0050 | identical | 0.0057 | 98.29% | 98.30% |
| Digits, large | 1 | 0.0003 | not run | 0.0004 | 98.65% | 98.64% |
| Text, small | 3 | 1.8073 | identical | 1.8075 | 43.82% | 43.86% |
| Text, medium | 3 | 1.6454 | identical | 1.6492 | 46.25% | 46.24% |
| Text, large | 1 | 1.4657 | not run | 1.4661 | 47.65% | 47.30% |

![Training loss with crashes](results/three_ways/convergence.png)

## Verdict

- 2.0 writes 6 to 7 times less than the original on text and 32 to 60 times less on digits. The gap widens as training
  settles.
- It adds less time than the original in all six networks.
- It is not exact. Its final loss was a little higher in every row, from 0.01% to 18%. Accuracy moved by at most 0.04
  points, except on the large text network, which lost 0.35 points in its single training.
- The original saving every 10th update writes 10% of the original's data, loses at most 9 updates of time in a crash and
  ends with the identical model (see SETTLE.md). It is about as fast as 2.0. 2.0 writes less than it on digits and more
  on text.

## Reproduce

```sh
python convergence/three_ways.py train OUT "digits/small/11/2.0, no crash" "digits/small/11/Pythia 2.0"
python convergence/three_ways.py cost OUT digits small     # on an otherwise idle machine
python convergence/three_ways_charts.py results/three_ways.json results/three_ways_cost.json results/three_ways
```
