# Pythia 2.0 without a minimum probability

With a decreasing learning rate, 2.0 without the 10% minimum writes less and less as training settles: in the end about 1% of the model
per update, against 11% before and 50% when the original saves every second update. With a constant learning rate the savings
do not grow in the same way. Saving everything less often, with the same total data, is still a strong rival.

![Data written during training](results/settle.png)

## The rules

1. The first checkpoint saves every weight. So does every recalculation, every 100 checkpoints. In the first 100, recalculations come at
   1, 2, 4, 8, 16, 32 and 64, because little is known about the movement yet.
2. Between them, a block of weights is saved with probability p = min(1, c × sensitivity × movement). There is no minimum, so a settled
   block gets a probability near 0.
3. Movement is the root mean square over 10 updates spread over the last interval. Sensitivity is √(batch size × v), with v from Adam.
4. c is the value for which the expected recovery error equals a fixed limit. As movement falls, fewer saves are needed to stay within it.

This is the rule `error` in `pythia2/blocks.py`, with the setting `limit`. The old rule is still the default.

## Setup

The digits and text networks with Adam, 6,000 updates, three seeds, a checkpoint after every update. The learning rate is
constant, or falls to zero along a cosine. Each run was crashed six times: in each third of training once at a random
update and once just before a recalculation. Every restart trained for 250 more updates. Times and memory come from separate
runs with a constant learning rate.

## Data written

Percent of the model per update, by sixths of training. 1% is the floor set by a full save every 100 checkpoints.

| Network, learning rate | Rule | 1 | 2 | 3 | 4 | 5 | 6 | Whole run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Digits, decreasing | before | 27.5 | 19.5 | 16.5 | 13.3 | 11.9 | 11.1 | 16.6 |
| Digits, decreasing | no minimum | 3.6 | 2.9 | 1.9 | 1.2 | 1.0 | 1.0 | 1.9 |
| Text, decreasing | before | 36.4 | 26.9 | 22.8 | 17.9 | 13.9 | 11.4 | 21.6 |
| Text, decreasing | no minimum | 22.8 | 29.3 | 23.0 | 11.9 | 3.6 | 1.1 | 15.3 |
| Digits, constant | before | 27.8 | 20.7 | 19.6 | 18.4 | 17.9 | 17.7 | 20.3 |
| Digits, constant | no minimum | 3.7 | 3.6 | 3.3 | 2.9 | 2.9 | 2.7 | 3.2 |
| Text, constant | before | 36.8 | 29.1 | 28.3 | 27.1 | 26.3 | 25.3 | 28.8 |
| Text, constant | no minimum | 23.3 | 34.1 | 36.8 | 37.4 | 37.5 | 37.3 | 34.4 |

With a constant learning rate the text weights keep moving from batch to batch, although the loss has almost stopped falling. So a gradient
near zero on average is not enough: the updates themselves must become small. With an interval of 1,000 and a decreasing learning rate, digits reached 0.1%.

## After a crash

Limit 1e-5. The loss gap is the average over the 250 updates after the restart, in thousandths, with the range over the three seeds.
"Updates behind" divides it by the loss removed per update.

| Network, learning rate | Before: loss gap | No minimum: loss gap | No minimum: updates behind | No minimum: test accuracy, points |
| --- | --- | --- | --- | --- |
| Digits, decreasing | −0.12 [−0.28, 0.00] | 0.56 [−0.63, 1.75] | 12 | 0.00 |
| Text, decreasing | 0.14 [−0.07, 0.32] | 0.34 [0.14, 0.69] | 1.9 | +0.02 |
| Digits, constant | −0.13 [−0.76, 0.46] | −0.32 [−1.18, 1.19] | −6 | 0.00 |
| Text, constant | 0.02 [−0.30, 0.45] | 0.11 [−0.13, 0.29] | 0.6 | +0.01 |

![Training loss after a crash](results/recovery.png)

With a decreasing learning rate, crashes just before a recalculation were the worst case: 24 updates behind on digits and 2.8 on text,
against −1.5 and 0.5 for crashes at a random update. On digits the ranges are wide and include zero.

## The limit

| Limit | Digits: data | Text: data | Digits: updates behind | Text: updates behind |
| --- | --- | --- | --- | --- |
| 1e-4 | 1.2% | 3.1% | 57 | 23 |
| 1e-5 | 1.9% | 15.3% | 12 | 1.9 |
| 1e-6 | 7.3% | 46.6% | 1.5 | 0.2 |

(Decreasing learning rate, whole run.) The limit is meant to be a change in loss, but it is not one in practice: at 1e-5, the measured change right after
recovery was 0.001 to 0.008. The estimate assumes that weights move in varying directions and that v measures the curvature.
Treat the limit as a setting to tune.

## Time and memory

Medians of three runs, updates 100 to 600, constant learning rate. "Extra memory" is an upper bound.

| Method | Digits: ms | Digits: extra MB | Text: ms | Text: extra MB |
| --- | --- | --- | --- | --- |
| No checkpoints | 5.5 | 0 | 18.7 | 0 |
| Original, every update | 11.5 | 4.1 | 28.0 | 5.2 |
| Original, every 2nd | 9.4 | 4.1 | 24.3 | 5.2 |
| Original, every 10th | 6.9 | 4.1 | 22.1 | 5.2 |
| Original, every 30th | 6.3 | 4.1 | 21.1 | 5.2 |
| 2.0 before | 8.7 | 3.0 | 24.9 | 3.9 |
| 2.0 no minimum, limit 1e-5 | 7.9 | 3.4 | 22.9 | 4.4 |

Text times varied by up to 6 ms between runs, so small differences there mean little. Storage is one copy of the model for all of them.

## The rival

Saving everything every k-th update can write the same total: every 52nd on digits and every 6th or 7th on text, with the decreasing learning rate. It returns an
exact model and is simpler. It costs less time during training, as the table shows for every 10th and 30th. After a crash it repeats k − 1 updates at
most, on average about 25 on digits and 3 on text. 2.0 repeats none, and its recovered model is about 12 and 2 updates behind.

So 2.0 gains when an update is expensive or crashes are frequent, because it does not repeat work. In these networks an update takes 6 to 19 ms, so
repeating 25 of them costs almost nothing, and the rival is cheaper overall. This has not been tested on a model with slow updates.

## Reproduce

```sh
python convergence/settle.py results/settle.json          # about 20 minutes on 4 cores
python convergence/settle_table.py results/settle.json
python convergence/settle_chart.py results/settle.json results/settle.png
python convergence/recovery_chart.py results/settle.json results/recovery.png
python convergence/settle_cost.py time.json digits time   # then text, and memory; on an idle machine
```

## Is the original faster because it is static?

`convergence/speed_parts.py` times the checkpoint call alone (results/speed_parts.json; 500 updates of each training,
two runs averaged; the first 100 checkpoints are left out).

| Milliseconds per checkpoint | Digits | Text |
| --- | --- | --- |
| Original, every checkpoint | 4.86 | 6.78 |
| 2.0, checkpoint with a recalculation (1 in 100) | 5.44 | 7.27 |
| 2.0, ordinary checkpoint | 1.29 | 2.79 |
| 2.0, average | 1.34 | 2.83 |
| Part of that average spent on choosing and recalculating | 0.17 | 0.23 |

A recalculation makes that one checkpoint slower than the original's, but it is rare. With made-up weights, 2.0 was
faster at every size from 1,000 to 5,000,000 weights. It was still somewhat faster when it saved every weight
(14.0 against 17.1 ms at 1,000,000), so part of its advantage comes from how the file is written, not from choosing.

## Does the original keep its quality when it saves every 10th update?

`convergence/real_crashes.py` kills one training six times with SIGKILL and restarts it from the files on disk
(results/real_crashes.json; decreasing rate, 6,000 updates; three trainings on digits, one on text).

| After six crashes | Digits, loss (seeds 11, 29, 47) | Digits, accuracy | Text, loss (seed 11) | Text, accuracy |
| --- | --- | --- | --- | --- |
| No crash | 0.0043, 0.0055, 0.0050 | 98.21, 98.34, 98.32% | 1.6396 | 46.56% |
| Original, every update | the same | the same | the same | the same |
| Original, every 10th update | the same | the same | the same | the same |
| 2.0 | 0.0048, 0.0066, 0.0057 | 98.29, 98.32, 98.28% | 1.6417 | 46.46% |

Both versions of the original end with every weight identical to the training without a crash. Saving every 10th update
repeats 0 to 9 updates per crash (6.9 on average here, because half the crash points are the worst case for 2.0, just
before a recalculation, which is also the worst case for every 10th). The repeated updates use the same batches,
because these programs draw each batch from the seed and the update number.
