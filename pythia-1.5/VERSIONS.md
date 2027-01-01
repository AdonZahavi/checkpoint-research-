# Four versions of Pythia 1.5, compared with the original

**The strict version is the one that is closest to the original.** On the 20 programs of the main comparison (the paper's four and the 16
[rebuilt loops](../sklearn-rebuilt/README.md)) its checkpoints have the same average size, byte for byte, and it fails after the same crashes. In one of the small
programs of the [second check](../verification/second-check/README.md) it also saves `best_loss`, which the original
leaves out. There it is right after all 8 crashes, and the original is wrong after 2.
No version can be exactly like the original on unchanged library code, because the original stops there. The strict version
has to add one rule: a call that it can't read may change everything it receives.

| | Original | Strict | Static | Reads its inputs | Comparing | Locals |
|---|---:|---:|---:|---:|---:|---:|
| Decides everything before the first update | yes | yes | yes | yes | **no** | yes |
| Needs only the source code to decide | yes | yes | yes | **no**, also the functions and types it was given | no | yes |
| Rebuilt loops, correct after a crash | 114 of 128 | 114 of 128 | 128 | 128 | 128 | 104 |
| 16 scikit-learn loops: accepted | 0 | 15 | 16 | 16 | 16 | 16 |
| … correct after a crash | – | 45 of 120 | 128 of 128 | 128 of 128 | 128 of 128 | 112 of 128 |
| 16 loops of three other libraries: accepted | not run | 14 | 16 | 16 | 16 | 16 |
| … correct after a crash | – | 15 of 109 | 123 of 123 | 123 of 123 | 124 of 124 | 115 of 123 |
| 400 scikit-learn loops, all crashes correct | not run | 124 | 352 | 352 | 353 | not run |
| Library loops with smaller checkpoints than Locals | – | 19 of 26 | 14 of 29 | 18 of 29 | 26 of 29 | – |
| Time per save on the rebuilt loops, original = 1 | 1 | 1.0 | 1.7 | 1.7 | 4.5 | 1.1 |
| Extra memory per save, original = 1 | 1 | 1.0 | 0.8 | 0.8 | 1.6 | 1.0 |

"Smaller than Locals" counts the loops where Locals recovers correctly and the version accepts the loop.

## How each version differs from the original

**Strict** (`version="strict"`). The names are those that may change and are needed at the start of the loop body, as in the original's
code. The saving and restoring is the original's own file, unchanged. New is only that library code can be read. It keeps the
original's weak points, and library code meets them often:

- In most cases it doesn't continue but starts again from the beginning. The original recognises a call by the printed form
  of all local variables. Library functions hold random generators, models and start times, which print differently in every process.
  The result is right, but the checkpoint was useless.
- Results needed only after the last update are missing.
- An argument that is changed in place is not changed in the caller's own object.
- NumPy's global random generator is not saved. That is one reason why its checkpoints are small.

**Static** (the default). The same rule for what to save. It adds the names needed after the loop, restores arguments in place, saves
the random generator if the code may use it, and recognises a call by the contents of its arguments. It chooses the names from the source code
alone. One question waits until the loop starts, before the first update: whether an object belongs to a Python class that changes itself when
it is only read ([why](../pythia-1.5/README.md#what-is-different)).

**Reads its inputs** (`version="inputs"`). Like static, but it reads the loop once more when the loop starts. At that moment
the functions and objects that were given are there, so it can read their code too. It also reads the `const` notes in the
sources of compiled Cython functions. Nothing has been trained yet, and nothing is decided later. This is static with
respect to training, but it isn't static in the original's full sense: the original decides once, before the program runs, and the same
loop always saves the same names. Here the choice can differ between two calls with different functions. Reading takes 6 to 290 ms per call of the function.

**Comparing** (commit bb9e2a2, not in the present code). It chose the names in advance and compared the contents of arguments at every save. It has the
smallest checkpoints on library code, and it is the slowest.

## What we recommend for the paper

Use **reads its inputs** as Pythia 1.5, and show **strict** next to it. Strict shows what the original's rule does on library code
without our repairs, and the difference between the two shows what the repairs are worth. If the paper should claim
"decided from the source code alone", use **static** instead: the recovery is the same and the checkpoints are larger.

Don't claim that Pythia saves less than Locals on libraries in general. It does for 18 of 29 loops.

## Limits

- The 32 loops and most of the 400 were used while writing Pythia 1.5, so these are not tests on unseen code. The version
  that reads its inputs was written after all of these results were known.
- The strict version had 2 GB of memory for each run in the wide test. A few loops used more than the machine has.
- Data sets are small. The random generator alone takes 2,600 bytes, which matters here and would not for a large model.
- Time and memory were measured on the rebuilt loops, where the versions make the same choice. With 20 times more rows (4 loops) the static version
  takes 1.4 times as long as the original (median), reads its inputs 1.5, comparing 2.5. It needs less than a third of the original's extra memory.

Results: `../outside-loops/results/`, `../sklearn-wide/results/`, `../sklearn-rebuilt/results.json` and `cost.json`, `tests/paper-programs.json`.
