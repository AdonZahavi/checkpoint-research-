# Pythia 1.5: checkpoints inside unchanged library code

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

## The same rule as Pythia

**Pythia 1.5 decides what to save by the rule in the paper: a name is saved if the loop may change it
and it is still needed.** The marker, saving after every update, and running the code before the loop
again are also the same. Pythia's own `@new` declarations are followed.

We ran the original, unchanged, and Pythia 1.5 on 14 programs with type notes: the four of the paper
(`trivial` is its noploop), five of ours, and five scikit-learn functions rewritten for Pythia. The original accepts 13.
**For all 13, both save the same names at every update** (`tests/same_as_pythia.py`, output in `tests/same-as-pythia.txt`). The paper's four:

| Program | Original and 1.5, every update | 1.5 adds at the last update |
|---|---|---|
| K-means | `centroids` | `clusters` |
| OMP | `S`, `target` | – |
| Pivoter | `counter`, `root_to_leaf_path` | – |
| Noploop | – | – |

**The addition repairs a gap between the paper and its code.** The paper asks what is needed at the head
of the loop. The code looks one step later, at the start of the body (`find_loop_entry` in
`graph_utils.py`), so it misses results that are read only after the last update. In K-means that is
`clusters`. If training uses all its planned updates and dies after the last save, the original continues
without an error and returns wrong labels. Pythia 1.5 also saves such names, once, when no updates are left.

We killed the paper's four programs after up to 11 different saves (`tests/paper_programs.py`, small inputs):

| Program | Original: mean bytes, correct | Locals | Pythia 1.5 |
|---|---:|---:|---:|
| K-means, stops by itself | 270, 10 of 10 | 1,036, 10 of 10 | 325, 10 of 10 |
| K-means, uses all updates | 269, **5 of 6** | 1,035, 6 of 6 | 430, 6 of 6 |
| OMP | 756, 6 of 6 | 3,809, 6 of 6 | 778, 6 of 6 |
| Pivoter | 173, 11 of 11 | 198, 11 of 11 | 192, 11 of 11 |
| Noploop | 72, 11 of 11 | 75, 11 of 11 | 91, 11 of 11 |

Before the last update Pythia 1.5 writes 19 to 55 bytes more per save, for its own bookkeeping. The five rewritten
scikit-learn functions are drafts and are not stored in this repository.

## What is different

The new part is what happens with code that has no type notes. Pythia stops. Pythia 1.5 goes on
and assumes the worst: an unknown call may change everything it receives. That can only make a
checkpoint larger. To avoid saving too much, it

1. reads the Python functions that the loop calls, and works out which arguments they change;
2. uses a table for NumPy, SciPy and the compiled functions of scikit-learn (`effects.py`);
3. leaves out work arrays that are always filled again before they are read;
4. compares an argument that might change with its old value, and writes it only if it did.

It also repairs problems we found in Pythia: loop bodies that end in `if/else`, arguments changed in
place, two names for one object, names without a value yet, and restarts that were not recognised
because of a start time or a random generator object.

| File | Role |
|---|---|
| `pythia15/analysis.py` | chooses the names |
| `pythia15/effects.py` | the table of what library calls change |
| `pythia15/transform.py` | writes the checkpointing version |
| `pythia15/persist.py` | saves and restores |
| `tests/test_pythia15.py` | small programs, each stopped after every save |
| `tests/same_as_pythia.py` | compares the chosen names with the original's |
| `tests/paper_programs.py` | crashes the paper's four programs with both versions |

## Limits

- **The table was written by hand** while looking at these 16 loops. A wrong entry could cause a wrong
  recovery. A missing one only makes checkpoints larger. Without its scikit-learn part all 16 loops still
  recover correctly, and no checkpoint grows by more than 2%.
- Code before the loop must give the same values when it runs again.
- Two arguments of the function must not share memory. Arrays must not hold Python objects.
- The global NumPy random generator and other global variables are not saved.
- An argument that the loop changes is restored inside the caller's own object for arrays, lists, dicts, sets,
  random generators and plain Python objects. Other kinds are refused with an error.
- A function given as an argument is not saved, the restarted run uses its own. If it changes data that it holds, this is refused.
- Two saved names that are different views of one array are refused with an error.
- `while` loops, generators and nested functions that rebind outer names are not supported.
