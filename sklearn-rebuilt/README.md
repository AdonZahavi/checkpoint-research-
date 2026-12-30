# 16 scikit-learn loops, rebuilt for the original Pythia

**Question:** if we rewrite scikit-learn's training loops in the form the original Pythia accepts, do they still
give scikit-learn's results, and do the original Pythia and Pythia 1.5 agree on them?

- **The rebuilt loops are correct.** Put back into scikit-learn's own classes, all 16 give scikit-learn's result
  byte for byte (three seeds, two settings each).
- **The original Pythia accepts all 16**, and it saves the same names at every update as Pythia 1.5 does on the same files.
- **After a crash they differ in one place, the very last save.** The table counts correct recoveries.

| | Rebuilt loops, original Pythia | Rebuilt loops, Locals | Rebuilt loops, Pythia 1.5 | Unchanged scikit-learn, Pythia 1.5 |
|---|---:|---:|---:|---:|
| Correct after a crash | 114 of 128 | 104 of 128 | 128 of 128 | 128 of 128 |
| Stops with an error | 12 | 0 | 0 | 0 |
| Wrong result, no error | 2 | 24 | 0 | 0 |

- **Original Pythia:** all 14 failures come from a crash after the last save. Names that are needed only after
  the loop are missing then. Twelve runs stop with `UnboundLocalError`, and t-SNE returns a wrong embedding twice.
  At every other point it recovered correctly. The [Pythia 1.5 page](../pythia-1.5/README.md) explains the cause.
- **Locals**, the paper's simple baseline, does not save arguments. In both NMF loops and SMACOF an argument is
  changed, and the result is silently wrong.

The original and the strict version of Pythia 1.5 give identical results here, see [the comparison of versions](../pythia-1.5/VERSIONS.md).

## Size

Mean bytes per save over three seeds, for training that stops by itself.

| # | Method | Original | Locals | Pythia 1.5 | Pythia 1.5 on unchanged scikit-learn |
|---:|---|---:|---:|---:|---:|
| 1 | Affinity propagation | 378,261 | 564,740 | 378,366 | 378,366 |
| 2 | Bistochastic scaling | 19,390 | 20,301 | 19,430 | 19,430 |
| 3 | K-means, Elkan | 122,197 | 122,275 | 122,314 | 124,935 |
| 4 | K-means, Lloyd | 13,506 | 13,577 | 13,614 | 13,634 |
| 5 | Graphical lasso | 5,138 | 5,151 | 7,811 | 9,650 |
| 6 | PLS, power method | 1,109 | 16,640 | 1,187 | 1,187 |
| 7 | Dictionary learning | 9,096 | 9,125 | 9,175 | 19,660 |
| 8 | Factor rotation | 5,868 | 12,509 | 5,908 | 5,908 |
| 9 | FastICA, parallel | 477 | 29,450 | 550 | 3,188 |
| 10 | NMF, coordinate descent | 7,906 | **wrong** | 8,015 | 12,549 |
| 11 | NMF, multiplicative update | 7,953 | **wrong** | 8,055 | 8,055 |
| 12 | Bagging | 18,919 | 18,930 | 18,969 | 36,835 |
| 13 | Spatial median | 228 | 232 | 303 | 303 |
| 14 | SMACOF | 1,202 | **wrong** | 1,278 | 78,402 |
| 15 | t-SNE | 1,689 | 2,729 | 1,764 | 32,037 |
| 16 | Randomized range finder | 12,989 | 16,222 | 13,029 | 15,613 |

**On the same files Pythia 1.5 writes about as much as the original:** 40 to 117 bytes more for 15 of the 16 loops. For graphical
lasso it writes 2,673 more, because it also saves NumPy's global random generator.

The last column is a different program: scikit-learn's own code, without type notes or `@new` helpers. For 8 of the 16 loops the size is
within 1% of the rebuilt loop. The others grow, most of all SMACOF and t-SNE. There the loop calls something that Pythia 1.5
can't read, so it assumes that the inputs may change and saves them. The rebuilt loops say that they don't, with a `@new` note.
So the difference comes from missing information, not from a different rule.

## Time and memory

`cost_test.py` measures what one save costs on the 16 rebuilt loops, the programs that all versions accept. Time is the
median over the updates of 7 runs. Extra memory is the largest amount of new memory during one save. The number is relative to
the original on the same loop, and the table gives the median and the range over the 16 loops.

| Compared with the original Pythia | Time per save | Extra memory per save |
|---|---:|---:|
| Pythia 1.5, strict version | 1.0 times (0.9 to 1.0) | 1.0 times (1.0 to 1.0) |
| Pythia 1.5, and the version that reads its inputs | 2.2 times (1.7 to 3.4) | 1.3 times (1.1 to 1.8) |
| Earlier Pythia 1.5, which compared arguments while running | 4.5 times (2.8 to 7.6) | 1.6 times (1.4 to 2.6) |
| Locals | 1.1 times (0.9 to 1.5) | 1.0 times (0.5 to 18) |

- **Deciding before the loop halved the time.** On these small loops a save takes 0.03 to 0.24 ms with the original and 0.08 to 0.78 ms with
  Pythia 1.5.
- **With 20 times more rows** (loops 3, 4, 7 and 14) Pythia 1.5 takes 1.3 to 1.8 times as long as the original, and the comparing version 1.8 to 3.8 times.
- **The rest of the difference is not the choice of what to save.** Pythia 1.5 copies arrays once more while writing, and it
  checks which arrays share memory. Both could be made cheaper.
- **Before the first update** Pythia 1.5 reads all inputs once, to recognise the same call after a crash. With large inputs this takes longer
  than in the original: 11 against 2 ms for K-means with 30,000 rows.
## How the loops were rebuilt

The algorithm and the order of the calculations stay the same. What changed is what the original Pythia can't
read: missing type notes were added, f-strings and `try` were removed, and calls it does not know were moved into small
helper functions marked `@new`. The compiled functions of scikit-learn are still called. `adapters.py` puts each
rebuilt loop in the place of scikit-learn's own, so the public classes run it.

This shows the price of the original's rules. Every loop needed a person to rewrite it, and a wrong `@new` note is
not detected by the original.

## Limits

- One person's rewriting (ours), small data sets, one thread.
- Times come from one machine, and the checkpoints were written to memory, not to a disk.
- The original's process-memory tool needs a compiled file and was switched off. It does not affect what is saved.

```
python rebuilt_test.py PYTHIA_FOLDER --out results.json
python cost_test.py PYTHIA_FOLDER [--scale 20]
```

`PYTHIA_FOLDER` is an unchanged copy of revision 7105170. The versions are those of [outside-loops](../outside-loops/README.md).
