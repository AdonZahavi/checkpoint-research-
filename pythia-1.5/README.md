# Pythia 1.5: checkpoints inside unchanged scikit-learn code

Pythia chooses what a training loop must save so that it can continue after a crash. The current
Pythia (revision 7105170) accepts none of the 16 scikit-learn loops in
[outside-loops](../outside-loops/README.md). Pythia 1.5 accepts all 16 without changing a line of them.

This is a separate program. It does not change or import the original Pythia, which stays as it is
for all earlier results. Pythia 2.0, for training that is not deterministic, is a later project.

## Use

```python
from pythia15.transform import checkpoint
from sklearn.cluster import KMeans

# module, function, and the line of the loop in scikit-learn 1.5.0
checkpoint("sklearn.cluster._kmeans", "_kmeans_single_elkan", line=554)
KMeans(8, algorithm="elkan", n_init=1, random_state=0).fit(X)
```

If the process dies, run the same script again and it continues from the last save. The installed
scikit-learn files are not changed: a generated copy of the module replaces the function in this
process only. For your own code, the `# type: int` marker works as in Pythia, without a line number.
It needs Python 3.12, like Pythia. Set `PYTHIA_CHECKPOINTS` to choose the folder for checkpoints.

## What is the same and what is new

The rule is Pythia's: save a name if the loop may change it **and** it is still needed. The marker,
saving after every update, and running the code before the loop again are also the same.

The new part is what happens with code that has no type information. Pythia stops. Pythia 1.5 goes on
and assumes the worst: an unknown call may change everything it receives. That can only make a
checkpoint larger. To avoid saving too much, it

1. reads the Python functions that the loop calls, and works out which arguments they change;
2. uses a table for NumPy, SciPy and the compiled functions of scikit-learn (`effects.py`);
3. leaves out work arrays that are always filled again before they are read.

It also repairs problems we found in Pythia: loop bodies that end in `if/else`, results that are only
needed after the loop, arguments changed in place, two names for one object, names without a value yet,
and restarts that were not recognised because of a start time or a random generator object.

| File | Role |
|---|---|
| `pythia15/analysis.py` | chooses the names |
| `pythia15/effects.py` | the table of what library calls change |
| `pythia15/transform.py` | writes the checkpointing version |
| `pythia15/persist.py` | saves and restores |
| `tests/test_pythia15.py` | 17 small programs, each stopped after every save |

## Limits

- **The table was written by hand** while looking at these 16 loops. A wrong entry could cause a wrong
  recovery. A missing one only makes checkpoints larger. Without its scikit-learn part all 16 loops still
  recover correctly, and 4 of them save more.
- Code before the loop must give the same values when it runs again.
- Two arguments of the function must not share memory. Arrays must not hold Python objects.
- The global NumPy random generator and other global variables are not saved.
- After recovery the returned values are right, but an array that the caller passed in and expects to be
  changed in place is not updated.
- Two saved names that are different views of one array are refused with an error.
- `while` loops, generators and nested functions that rebind outer names are not supported.
