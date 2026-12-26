# What a 2.0 checkpoint costs, and how to make it cheaper

Giving one probability to each block of 1,024 neighbouring weights, instead of to each weight, removes the extra cost
of the first version. With it, 2.0 wrote less, used less extra memory and was no slower than the original Pythia, in the
same storage space. Saving everything every second update is still faster and exact, but it uses more memory.

Networks: digits (235,146 weights) and text (298,081 weights), both with Adam. See [CONVERGENCE.md](CONVERGENCE.md).

## How often to recalculate the probabilities

Checkpoint after every update, 3,000 updates, five seeds with five crashes each. The first two data columns compare with
saving everything. The last third of training is closer to what a long training run would see.

| Recalculate every | Digits: data written | Text: data written | Digits, last third | Text, last third | Digits: updates behind | Text: updates behind |
| --- | --- | --- | --- | --- | --- | --- |
| 5 | 38% | 44% | 36% | 43% | −0.1 [−1.9, 3.1] | 1.0 [0.4, 1.8] |
| 10 | 30% | 37% | 28% | 36% | 0.2 [−1.5, 1.9] | 1.3 [0.2, 2.2] |
| 20 | 26% | 34% | 24% | 32% | −2.4 [−3.8, −0.8] | 1.3 [0.5, 2.2] |
| 50 | 24% | 32% | 21% | 30% | −0.9 [−4.5, 1.3] | 1.3 [0.9, 1.9] |
| 100 | 24% | 32% | 21% | 29% | −2.1 [−4.8, −0.4] | 1.8 [1.2, 2.7] |
| 500 | 28% | 40% | 20% | 29% | −2.1 [−4.2, −0.1] | 0.7 [0.1, 1.6] |
| 1,000 | 35% | 50% | 20% | 29% | −3.6 [−6.5, −1.8] | −0.1 [−1.4, 1.2] |

- Going from 10 to 100 reduces the data written. Beyond 100 there is almost nothing left to save, because every weight keeps at least a 10%
  chance of being saved and fast weights keep a high one.
- 500 and 1,000 wrote more in total. The first probabilities are set at the first update, when nearly everything moves,
  and are then kept for 500 or 1,000 updates. A long training run would hardly notice this.
- Recovery did not get worse with longer intervals. Test accuracy changed by at most 0.03 points in every row.
- Negative numbers mean a slightly lower loss than the uninterrupted run. A possible reason is that a mix of older and newer
  weights acts like an average. We have not tested it. Late in the digits training the loss barely falls, so there one
  "update behind" is a very small difference in loss.

The last-third columns were measured on the block version, which saves the same share by design.

## Where the first version lost

| Cost | Cause | Change |
| --- | --- | --- |
| Time | Collecting scattered weights took about 4 ms, drawing a random number for each weight 1 ms, tracking movement 0.6 ms (measured on 298,081 weights) | Collect by position, and track movement only before a recalculation. With blocks: one draw per block, and whole blocks are copied |
| Memory | A second copy of the weights and several numbers per weight | Keep the older weights only just before a recalculation. With blocks: one probability per block |
| Storage | The file held a full save and every partial save since, up to 7 times (digits) and 9 times (text) the model at an interval of 10 | With blocks: overwrite each block in its own place, so the file is one copy of the model |

Overwriting in place is not possible for an exact method with a single copy, because a crash during the write leaves a mix of older and
newer weights. In 2.0 every recovery is such a mix already, so it is safe here. The last checkpoint is exact once it is fully written.

## Result

Checkpoint after every update, recalculation every 10. Times are medians of five runs of 61 updates on one idle machine.
Memory is the most that a method held on top of the training itself. It is an upper bound, the sum of what is kept
and the largest temporary use. Storage is the largest file.

| Digits | Time per update | Data written | Extra memory | Storage |
| --- | --- | --- | --- | --- |
| No checkpoints | 2.3 ms | 0 | 0 | 0 |
| Original Pythia | 5.2 ms | 2.8 MB | 4.1 MB | 2.8 MB |
| 2.0, first version | 9.9 ms | 1.3 MB | 17.4 MB | 18.8 MB |
| 2.0, single weights, less waste | 6.7 ms | 1.3 MB | 13.2 MB | 18.8 MB |
| 2.0, blocks | 4.2 ms | 1.3 MB | 3.0 MB | 2.9 MB |
| Original Pythia, every 2nd update | 3.8 ms | 1.4 MB | 4.1 MB | 2.8 MB |

| Text | Time per update | Data written | Extra memory | Storage |
| --- | --- | --- | --- | --- |
| No checkpoints | 5.9 ms | 0 | 0 | 0 |
| Original Pythia | 10.2 ms | 3.6 MB | 5.2 MB | 3.6 MB |
| 2.0, first version | 16.6 ms | 1.8 MB | 23.4 MB | 32.7 MB |
| 2.0, single weights, less waste | 12.0 ms | 1.8 MB | 20.5 MB | 32.7 MB |
| 2.0, blocks | 8.8 ms | 1.8 MB | 3.9 MB | 3.6 MB |
| Original Pythia, every 2nd update | 8.4 ms | 1.8 MB | 5.2 MB | 3.6 MB |

- Over longer runs of 998 updates the block version took 4.5 ms against 5.6 ms on digits, but 10.0 ms against 10.3 ms on text. On
  text that is within the variation between runs, so treat it as a tie.
- The operating system writes whole 4 KB pages. Measured there, the block version wrote 1.11 MB (digits) and 1.77 MB (text) per update,
  against 2.83 and 3.58 MB for the original.
- With single weights and an interval of 1,000, the file reached 1.8 GB (digits) and 3.2 GB (text), and a restart took 6 and 10
  seconds. With blocks the file stays at one copy and a restart takes the same time at every interval.

## Do blocks still recover well?

The same crashes as above, with blocks.

| Recalculate every | Digits: updates behind | Text: updates behind |
| --- | --- | --- |
| 5 | 0.3 [−0.7, 1.4] | 1.1 [0.5, 1.9] |
| 10 | 0.0 [−0.9, 1.0] | 1.4 [0.5, 2.3] |
| 20 | −0.3 [−3.1, 1.5] | 1.4 [0.7, 2.2] |
| 50 | −1.0 [−4.0, 1.2] | 1.8 [1.2, 2.9] |
| 100 | −1.0 [−3.8, 1.1] | 1.5 [0.9, 2.3] |
| 500 | −0.6 [−3.5, 1.3] | 1.1 [0.4, 2.3] |
| 1,000 | −1.3 [−3.0, 0.2] | 0.6 [0.1, 1.4] |

Yes, about as well as single weights. These restarts used the saved blocks, without a crash in the middle of a write.
Crashes during a write are covered by the tests on a small example.

## The method to beat

Saving everything every second update with the original's own save writes about as much as 2.0 at an interval of 10, is faster,
and returns an exact model. A crash repeats at most one update. The block version has one advantage over it: less extra memory.

At an interval of 100, 2.0 writes about as much as saving everything every third or fourth update. In 998-update runs that took 3.9 ms (every 4th, digits)
and 8.4 ms (every 3rd, text), again less than the block version at an interval of 10.

## Reproduce

```sh
python convergence/interval.py results/interval.json             # about 9 minutes on 4 cores
python convergence/interval.py results/blocks.json --blocks
python convergence/catchup.py results/interval.json              # also for blocks.json
python convergence/memory.py results/memory.json
python convergence/disk_writes.py
# on an otherwise idle machine:
python convergence/cost.py results/cost.json
python convergence/interval_cost.py digits.json digits           # then text; results/interval_cost.json holds both
```

`*_first_version.json` were measured the same way on the code of commit `cad77cc`.
