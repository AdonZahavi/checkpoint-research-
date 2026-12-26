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

## Size

Mean bytes per save over three seeds, for training that stops by itself.

| # | Method | Original | Locals | Pythia 1.5 | Pythia 1.5 on unchanged scikit-learn |
|---:|---|---:|---:|---:|---:|
| 1 | Affinity propagation | 378,261 | 564,740 | 378,371 | 378,371 |
| 2 | Bistochastic scaling | 19,390 | 20,301 | 19,432 | 19,432 |
| 3 | K-means, Elkan | 122,197 | 122,275 | 122,261 | 122,328 |
| 4 | K-means, Lloyd | 13,506 | 13,577 | 13,561 | 13,606 |
| 5 | Graphical lasso | 5,138 | 5,151 | 7,820 | 9,664 |
| 6 | PLS, power method | 1,109 | 16,640 | 1,189 | 1,189 |
| 7 | Dictionary learning | 9,096 | 9,125 | 11,730 | 9,410 |
| 8 | Factor rotation | 5,868 | 12,509 | 5,910 | 5,910 |
| 9 | FastICA, parallel | 477 | 29,450 | 552 | 602 |
| 10 | NMF, coordinate descent | 7,906 | **wrong** | 8,005 | 8,019 |
| 11 | NMF, multiplicative update | 7,953 | **wrong** | 8,062 | 8,062 |
| 12 | Bagging | 18,919 | 18,930 | 18,976 | 18,997 |
| 13 | Spatial median | 228 | 232 | 305 | 305 |
| 14 | SMACOF | 1,202 | **wrong** | 1,280 | 44,332 |
| 15 | t-SNE | 1,689 | 2,729 | 1,766 | 1,977 |
| 16 | Randomized range finder | 12,989 | 16,222 | 13,031 | 13,031 |

On the same files Pythia 1.5 writes 42 to 110 bytes more than the original for 14 of the 16 loops. For graphical lasso and
dictionary learning it writes about 2,700 more, because it also saves NumPy's global random generator.

The last column is a different program: scikit-learn's own code, without type notes or `@new` helpers. The sizes are close,
except for SMACOF (44,332 against 1,280 bytes). There Pythia 1.5 writes an array again at every save although the loop
does not change it. That is safe but wasteful, and could be improved.

## How the loops were rebuilt

The algorithm and the order of the calculations stay the same. What changed is what the original Pythia can't
read: missing type notes were added, f-strings and `try` were removed, and calls it does not know were moved into small
helper functions marked `@new`. The compiled functions of scikit-learn are still called. `adapters.py` puts each
rebuilt loop in the place of scikit-learn's own, so the public classes run it.

This shows the price of the original's rules. Every loop needed a person to rewrite it, and a wrong `@new` note is
not detected by the original.

## Limits

- One person's rewriting (ours), small data sets, one thread.
- Time was not measured.
- The original's process-memory tool needs a compiled file and was switched off. It does not affect what is saved.

```
python rebuilt_test.py PYTHIA_FOLDER --out results.json
```

`PYTHIA_FOLDER` is an unchanged copy of revision 7105170. The versions are those of [outside-loops](../outside-loops/README.md).
