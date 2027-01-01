# Pythia 1.5: checkpoints inside unchanged library code

Pythia chooses what a training loop must save so that it can continue after a crash. The current
Pythia (revision 7105170) accepts none of the 16 scikit-learn loops in
[outside-loops](../outside-loops/README.md). Pythia 1.5 accepts all 16 without changing a line of them.
In a [test across scikit-learn](../sklearn-wide/README.md) it was right for 92 of 109 loops that were kept aside, refused
17 with an error, and was wrong for none.

This is a separate program. It does not change or import the original Pythia, which stays as it is
for all earlier results. Pythia 2.0 is a separate project.

There are three versions: the default, a **strict** one that stays closest to the original, and one that also reads the functions
it is given. [VERSIONS.md](VERSIONS.md) compares them in one table.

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
process only. A loop inside a class is named
`"Class.method"`. For your own code, the `# type: int` marker works as in Pythia, without a line number.
It needs Python 3.12, like Pythia. Set `PYTHIA_CHECKPOINTS` to choose the folder for checkpoints.

## The same rule as Pythia

**Pythia 1.5 decides what to save by the rule in the paper: a name is saved if the loop may change it
and it is still needed. Like Pythia, it decides this by reading the code, before the first update.** The marker, saving after every update, and running the code before the loop
again are also the same. Pythia's own `@new` declarations are followed.

We ran the original, unchanged, and Pythia 1.5 on 30 programs with type notes: the four of the paper
(`trivial` is its noploop), five of ours, five early drafts of scikit-learn functions, and the
[16 rebuilt scikit-learn loops](../sklearn-rebuilt/README.md). The original accepts 29, all but one draft.
**For all 29, both save the same names at every update** (`tests/same_as_pythia.py`, output in `tests/same-as-pythia.txt`). The paper's four:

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
| K-means, stops by itself | 270, 10 of 10 | 1,036, 10 of 10 | 260, 10 of 10 |
| K-means, uses all updates | 269, **5 of 6** | 1,035, 6 of 6 | 365, 6 of 6 |
| OMP | 756, 6 of 6 | 3,809, 6 of 6 | 682, 6 of 6 |
| Pivoter | 173, 11 of 11 | 198, 11 of 11 | 292, 11 of 11 |
| Noploop | 72, 11 of 11 | 75, 11 of 11 | 116, 11 of 11 |

Pythia 1.5 writes 44 to 119 bytes more for its own bookkeeping in Pivoter and Noploop. For programs with arrays it writes less than the original, because
it notes the kind and shape of each array in one short line. The last save of K-means also holds `clusters`. The five early
drafts are not stored in this repository.

## What is different

The new part is what happens with code that has no type notes. Pythia stops. Pythia 1.5 goes on
and assumes the worst: an unknown call may change everything it receives. That can only make a
checkpoint larger. To avoid saving too much, it

1. reads the Python functions that the loop calls, and works out which arguments they change;
2. uses a table for NumPy, SciPy and the compiled functions of scikit-learn (`effects.py`);
3. leaves out work arrays that are always filled again before they are read;
4. saves an argument that may change with everything inside it, and restores it in the caller's own object.

**Nothing is compared or measured while the loop runs to decide what to save.** Up to commit 928e5dd it was different: arguments were
compared with their old contents at every save. That gave smaller checkpoints for library code, but it was not a static method any more.
What replaced each decision:

| Decided while running, before | Decided before the loop, now |
|---|---|
| Which arguments, and which objects inside them, had changed | All objects inside every argument that the loop may change |
| Whether an object that a saved name refers to had changed | It is always written, as in the original |
| Whether NumPy's global random generator had changed | Saved if the code uses it or calls something that can't be read |
| Whether a function given as an argument had changed its own numbers | Refused before the loop if its code gives them new values |
| Whether an object that can't be restored had changed | Refused before the loop if the loop may change it |

**One question waits until the loop starts, before the first update.** The analysis takes it for granted that reading an object leaves it as
it is: `x[k]`, `x + y`, `x.rate`, `for a in x`. That is true for arrays, lists and dicts. A class written in Python can do
anything there, for example shuffle its data. The source code of the loop doesn't say of which class an object is, so Pythia 1.5 notes the question while it
reads the code, and answers it once, when the loop starts, by reading the code of the class. If the class may change itself, its
objects are saved too, with the random generators that it may use. On the programs that we compared with the original,
the answer never changes what is saved. The alternative is to assume the worst for every object. That made Pivoter's checkpoint grow from 285 to 2,926 bytes when we tried it.

Two things still happen during the run, and neither chooses what may be saved. The names needed only after the loop are chosen before it, but
they are written at the last update, so the program asks the loop's `range` whether updates are left. And a save is refused if the
arrays share memory in a way that can't be restored.

The price is size. On programs with type notes the checkpoints are as small as before. On unchanged library code they grow when the
loop calls something that can't be read, such as a function given as an argument
([sizes](../outside-loops/README.md#crash-tests-with-pythia-15)).

After [Alon's second check](../verification/second-check/README.md) we wrote 483 more small programs in
[fourteen rounds](../verification/repair-rounds/README.md), and repaired every silent wrong result that is not under Limits below.

It also repairs problems we found in Pythia: loop bodies that end in `if/else`, arguments changed in
place, two names for one object, names without a value yet, and restarts that were not recognised
because of a start time or a random generator object.

| File | Role |
|---|---|
| `pythia15/analysis.py` | chooses the names |
| `pythia15/effects.py` | the table of what library calls change |
| `pythia15/transform.py` | writes the checkpointing version |
| `pythia15/persist.py` | saves and restores |
| `pythia15/strict.py` | the strict version, which uses the original's own run-time file |
| `pythia15/inputs.py` | the version that also reads the functions it is given |
| `tests/test_pythia15.py` | small programs, each stopped after every save |
| `tests/test_given_functions.py` | the same for loops that call a function or object they were given |
| `tests/same_as_pythia.py` | compares the chosen names with the original's |
| `tests/paper_programs.py` | crashes the paper's four programs with both versions |

## Limits

- **The table was written by hand** while looking at these 16 loops. A wrong entry could cause a wrong
  recovery. A missing one only makes checkpoints larger. Without its scikit-learn part all 16 loops still
  recover correctly, but K-means and the range finder then save their input data too.
- Code before the loop must give the same values when it runs again.
- **Data kept outside the variables of the function is not saved, and the result can be wrong without an error**: global variables, class
  attributes, attributes of functions, default values that change, and functions with a cache. The original has the same limit. If the loop changes a
  global variable in plain sight, there is a warning. The exceptions are the global random generators of NumPy and of Python.
- `@new` is trusted, as in the original. On a function that does change something the result can be wrong.
- An argument that the loop changes is restored inside the caller's own object for arrays, lists, dicts, sets,
  random generators, files in memory and plain Python objects. Other kinds are refused with an error.
- **A loop over a Python generator is refused with an error**, because Python can't write a generator to a file. Some
  mini-batch training loops work this way.
- A function given as an argument is not saved, the restarted run uses its own. Lists and arrays that it holds are saved.
  If it changes a number that it holds, this is refused.
- Parts of masked arrays, matrices and arrays in files keep their link to the whole, as ordinary arrays do.
- Saved arrays that share memory keep sharing it. The rare cases where this can't be done are refused.
- A restored number or string is an equal copy. Code that compares them with `is` can notice.
- If the values before the loop differ after a restart, for example because they contain memory addresses, the save is
  not used and the loop starts again.
- `while` loops, `match`, generator functions, classes made inside the function and nested functions that rebind outer names are refused.
