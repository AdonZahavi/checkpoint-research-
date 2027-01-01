# Rounds of repairs on Pythia 1.5

[Alon's second check](../second-check/README.md) found 13 small programs where Pythia 1.5 continued after a crash and gave a wrong result
without an error. We repaired them. Then we wrote new programs, looked for new wrong results, repaired those and ran everything
again. Rounds 10 and 11 found nothing. Round 12 came later, from one question about the second name of an input, and round 13 from
five programs that the repaired copy of the original Pythia got wrong. Rounds 14 and 15 came with the faster way of saving.

Each program is a short training loop with 12 updates. It is killed after up to six different saves, started again, and its result
is compared bit by bit with a run without checkpoints.

| Round | What the programs do | Programs | Wrong when first run |
|---|---|---:|---:|
| 1 | Alon's small programs | 25 | 14 |
| 2 | many ways to write a training loop | 50 | 7 |
| 3 | the same, less common | 39 | 2 |
| 4 | realistic training scripts | 33 | 1 |
| 5 | iterators, properties, text buffers, functions made inside a function | 49 | 5 |
| 6 | objects inside lists and dicts, operators of own classes | 40 | 6 |
| 7 | ordinary training of many models | 33 | 0 |
| 8 | data loaders, metrics, pandas, sparse matrices | 48 | 3 |
| 9 | data kept in very unusual places | 55 | 18 |
| 10 | typical course projects and code of papers | 35 | 0 |
| 11 | the loop inside a method of a trainer, an agent or an own scikit-learn model | 21 | 0 |
| 12 | a second name for an input or another array, which is changed after the loop | 19 | 5 |
| 13 | the loop swaps the items of a list, or keeps `d.keys()` or `d.values()` | 22 | 0 (10 stopped with an error) |
| 14 | masked arrays, matrices and own classes of arrays, with parts that share their memory | 21 | 15 |
| 15 | arrays of every kind of number, order and shape | 17 | 1 |

    python verification/repair-rounds/check.py            # all rounds, about 6 minutes (faster with --parts 4 --part 0 to 3)
    python verification/repair-rounds/check.py 10 11      # two of them

It needs Python 3.12, `pip install numpy==1.26.4 scipy==1.17.1 scikit-learn==1.5.0 pandas==3.0.6`, and Linux or macOS. `results.txt` is the output with the repaired version.

**With the repaired version, 460 of the 482 programs of rounds 2 to 15 are right after every kill, 15 are refused with an error, and 7 are wrong.** Of Alon's 25
programs 22 are right and 3 are wrong. All ten wrong ones are of the two kinds below.

## What is still wrong

Data that is kept outside the variables of the function is not saved, and the result after a crash is wrong. The original Pythia has
the same limit. In these programs it is a global variable, a class attribute, an attribute of a function, a default value that changes,
or a function with a cache. If the loop changes a global variable in plain sight, Pythia 1.5 now gives a warning.

In two of Alon's programs `@new` stands on a function that does change something. The original trusts `@new` too, and is wrong as well.

## An input with a second name

`b = x` or `b = x[:]` gives an input a second name. If a restart makes `b` a separate copy, a later change to `x` doesn't reach it. Round 12 tests this.
The default version now keeps the link in all 19 programs. Five of them, where `b` is a slice, were wrong before.

- **The price is size.** For `b = x`, Pythia 1.5 writes all of `x` at every save, although the loop doesn't change it: 800,303 bytes for 100,000 numbers.
- The strict version still loses the link for a slice.

## Swapped items and the keys of a dict

Swapping two items of a list was always right in round 13, because a checkpoint refers to an object by its number and not by its place in the list.
Ten programs stopped with an error, because Python can't write `d.keys()`, `d.values()` or `d.items()` to a file. Pythia 1.5 now
writes the dict and the name of the method, so the keys stay linked to the dict.

## Masked arrays and matrices

Until round 14, a part of a masked array or matrix (`m[0:2]`) came back as a separate copy, and a change of the mask of an input was lost. Both
continued with a wrong result without an error. Now the numbers and the mask are saved as two ordinary arrays, and a part keeps its link to the whole.

## What is refused

Some programs stop with an error before the first update or at the first save. Nothing wrong is written, but there is no checkpoint either: a
Python generator that lives through the loop, `match`, a class made inside the function, a nested function with `nonlocal`, and a few
kinds of objects that Python can't write to a file.

## What the repairs changed elsewhere

- **On the 16 [rebuilt loops](../../sklearn-rebuilt/README.md), which the original accepts, and on the paper's four programs, the checkpoints have exactly the same size as
  before the repairs.** The time per save (2.3 times the original in the same measurement) and the extra memory (1.3 times) are also the same. The start of
  a loop takes about 0.005 seconds longer, once. With 20 times more rows (4 loops) the time per save did not change by more than the measurements differ among themselves.
- The 16 scikit-learn loops recover after 128 of 128 crashes, the 16 loops of other libraries after 124 of 124, and in the
  [test across scikit-learn](../../sklearn-wide/README.md) 352 loops are right, all as before. The three wrong ones there were wrong before too.
- Some checkpoints of library code are larger, most of them by 2,600 bytes for a random generator that is now saved. In the test across
  scikit-learn 47 of 355 loops grew by more than 10%.
- Python 3.12.16 works. Before, every loop was refused there.
