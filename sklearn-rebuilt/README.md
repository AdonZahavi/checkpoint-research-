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
| 1 | Affinity propagation | 378,261 | 564,740 | 378,250 | 378,250 |
| 2 | Bistochastic scaling | 19,390 | 20,301 | 19,348 | 19,348 |
| 3 | K-means, Elkan | 122,197 | 122,275 | 122,182 | 124,735 |
| 4 | K-means, Lloyd | 13,506 | 13,577 | 13,491 | 13,487 |
| 5 | Graphical lasso | 5,410 | 5,424 | 8,020 | 9,838 |
| 6 | PLS, power method | 1,109 | 16,640 | 1,107 | 1,107 |
| 7 | Dictionary learning | 9,096 | 9,125 | 9,126 | 19,571 |
| 8 | Factor rotation | 5,868 | 12,509 | 5,881 | 5,881 |
| 9 | FastICA, parallel | 477 | 29,450 | 468 | 3,075 |
| 10 | NMF, coordinate descent | 7,906 | **wrong** | 7,920 | 12,412 |
| 11 | NMF, multiplicative update | 7,953 | **wrong** | 8,006 | 8,006 |
| 12 | Bagging | 18,919 | 18,930 | 18,967 | 36,751 |
| 13 | Spatial median | 228 | 232 | 220 | 220 |
| 14 | SMACOF | 1,202 | **wrong** | 1,248 | 78,303 |
| 15 | t-SNE | 1,689 | 2,729 | 1,687 | 31,848 |
| 16 | Randomized range finder | 12,989 | 16,222 | 12,947 | 15,500 |

**On the same files Pythia 1.5 writes about as much as the original:** from 42 bytes less to 53 bytes more for 15 of the 16 loops, and less for 9 of them. For graphical
lasso it writes 2,610 more, because it also saves NumPy's global random generator.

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
| Pythia 1.5, strict version | 1.0 times (0.9 to 1.1) | 1.0 times (1.0 to 1.0) |
| Pythia 1.5, and the version that reads its inputs | 1.7 times (1.3 to 3.2) | 0.8 times (0.02 to 1.5) |
| Before January 2027 | 2.2 times (1.7 to 3.4) | 1.3 times (1.1 to 1.8) |
| Earlier Pythia 1.5, which compared arguments while running | 4.5 times (2.8 to 7.6) | 1.6 times (1.4 to 2.6) |
| Locals | 1.1 times (0.9 to 1.5) | 1.0 times (0.5 to 18) |

- On these small loops a save takes 0.04 to 0.29 ms with the original and 0.07 to 0.87 ms with Pythia 1.5. The slowest is bagging, which
  saves many Python objects.
- **With 20 times more rows** (loops 3, 4, 7 and 14) Pythia 1.5 takes 0.75 to 1.5 times as long as the original. It is faster for K-means (Elkan), which
  saves 2.4 MB, and there it needs 15 KB of extra memory instead of 3.2 MB.
- **Arrays are not copied any more.** The original copies them into one block of bytes and then writes it. Pythia 1.5 writes them from
  where they are. What is left of the difference is a fixed cost per object, for example for checking which arrays share memory.
- **Before the first update** Pythia 1.5 reads all inputs once, to recognise the same call after a crash. With large inputs this takes longer
  than in the original: up to 21 ms against 1 ms, in SMACOF with 20 times more rows. An input with 50,000 small lists takes about 0.3 seconds.
- The two rows with earlier versions were measured in December 2026 (`cost-earlier.json`), the others with the present version (`cost.json`).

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
