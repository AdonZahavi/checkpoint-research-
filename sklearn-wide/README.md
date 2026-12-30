# Does Pythia 1.5 work across scikit-learn?

We found every loop in scikit-learn 1.5.0, ran the ones that Pythia 1.5 supports on real inputs, crashed them, and
compared the results with the unchanged library byte for byte.

**On the loops that were kept aside until the end, Pythia 1.5 was right for 92 of 109 and wrong for none.** It refused the
other 17 with an error message.

| Loops | Tested | Correct | Refused with an error | Started again | Wrong | Crashes |
|---|---:|---:|---:|---:|---:|---:|
| In classes, kept aside | 109 | **92** | 17 | 0 | 0 | 372 |
| In classes, used while repairing | 121 | 105 | 16 | 0 | 0 | 473 |
| In functions, used while repairing | 170 | 155 | 12 | 0 | 3 | 726 |
| Together | 400 | 352 | 45 | 0 | 3 | 1,571 |

The correct loops include the training loops of gradient boosting, AdaBoost, multilayer perceptrons, Gaussian mixtures,
mini-batch K-means, Bayesian ridge, factor analysis, the restricted Boltzmann machine and BIRCH.

These are the numbers of the default version. The version that reads its inputs gives the same ones. The strict version, which behaves
like the original, is right for 124 of the 400 ([comparison](../pythia-1.5/VERSIONS.md)).

## What was not tested

Scikit-learn has 707 outermost loops outside its tests. This is where they went:

| | Loops |
|---|---:|
| Tested here | 400 |
| Already covered by the [16 loops](../outside-loops/README.md) that Pythia 1.5 was written with | 16 |
| `while` loops and generator functions, which Pythia 1.5 does not support | 97 |
| With the recorded inputs, no update of the loop was completed | 133 |
| No input could be recorded or repeated | 61 |

So this is not proof for all of scikit-learn. It covers 416 of the 610 loops of a supported kind.

## What fails, and why

- **Refused, 45 loops.** In most cases the loop goes over a Python generator, or holds one. Python can't write a generator to a file.
  This matters for training: `MiniBatchNMF`, `MiniBatchDictionaryLearning` and `IncrementalPCA` take their batches
  from a generator. The other cases are compiled objects that a loop changes, such as `Tree` in gradient boosting's `_update_terminal_regions`.
- **Wrong, 3 loops, all in helper code.** One counts HTML elements in a global variable, and Pythia 1.5 does not save
  global variables. The other checks that a number is the same Python *object* (`is`), and a restored number is an equal copy.
  The third, `_safe_repr`, keeps memory addresses, which differ in every process. The restarted run stops with a `KeyError`.

## How the test works

1. `loops.py` finds the loops in the source files.
2. `record_calls.py` runs scikit-learn's own test suite and keeps the arguments of each function with a loop. The inputs
   are the ones scikit-learn's authors chose, not ours.
3. `replay.py` makes the same call without and with checkpoints. It kills the process with SIGKILL after the first, the middle and the last save,
   and calls again in a new process. That run must continue from the save. The returned value, all arguments and
   NumPy's random generator must then equal those of the unchanged function.

The rules for the two halves were committed (1f161a9) before Pythia 1.5 had read a loop inside a class. The half that was
kept aside first ran with the version in commit c9d40bd (`results/methods-b-first.json`). Repeating the tests on the
three other libraries then showed problems with statsmodels and scikit-image, and led to three small repairs. With version bb9e2a2
the half that was kept aside gave the same result again.

**The table shows the present version, which decides everything before the loop starts.** For it this test is a repetition, not a test
on unseen code. Compared with bb9e2a2 (`results/*-comparing.json`), two of the 400 loops changed: `DictVectorizer._transform`
is now refused, because the loop may change an iterator that the caller gave it, and `_safe_repr` used to start again from the beginning.

## What the test repaired

The version before this test (65441bf) supported only functions. It was right for 143 of 172, refused 17, and was **wrong for 11**
(`results/functions-first.json`). The repairs are general, none is for one scikit-learn function:

- Objects that point to each other, such as the tree in BIRCH, are restored in place, so the links stay intact.
- Arrays that share memory still share it after a restart.
- NumPy's global random generator is saved if the loop uses it.
- Loops inside classes are supported.

## Limits

- The inputs are those of unit tests, so most are small.
- At most two calls per loop were crashed, at up to three points each.
- A result that scikit-learn itself does not repeat exactly, for example with several threads, was left out.
- Time and size were not studied here. See [sklearn-rebuilt](../sklearn-rebuilt/README.md).

```
CAPTURE_FOLDER=calls python -m pytest -p record_calls --pyargs sklearn
python replay.py calls --part methods-b --out results/methods-b.json
```

The recorded calls (Python pickles) are not stored here. Versions: Python 3.12.3, NumPy 1.26.4, SciPy 1.17.1, scikit-learn 1.5.0.
