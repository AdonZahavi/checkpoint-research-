# Does Pythia accept training loops it was not written for?

**As published, 0 of 16 scikit-learn loops are accepted by Pythia 7105170.** This is the first step of a longer test. It shows that unprepared library code does not pass. It does not show that Pythia cannot handle these methods, because most rejections happen before Pythia studies the loop.

The 16 loops are every loop in scikit-learn 1.5.0 that meets a written rule, fixed before Pythia saw any of them: a top-level function outside the tests and bundled packages, with an outermost `for` over `range(...)` whose range names an iteration count (`iter`, `epoch`, `n_estimators`, `n_stages`, `n_steps` or `n_boost`). Nobody picked them by hand. The only change was the `# type: int` marker that tells Pythia which loop to checkpoint, made in a temporary copy.

## Why each loop was rejected

"First stop" is the actual reason when Pythia gets the whole published file. "Function alone" is a diagnosis: the same unchanged function with the file's imports, without the rest of the file. Pythia reports one problem at a time, so fixing the first one can reveal another.

| # | Method | First stop, whole file | Function alone |
|---:|---|---|---|
| 1 | Affinity propagation | Reader: keyword-only parameter without a default | Same |
| 2 | Bistochastic scaling | Unknown call: `make_nonnegative` | Same |
| 3 | K-means, Elkan | Reader: a decorator elsewhere in the file | f-string |
| 4 | K-means, Lloyd | Reader: a decorator elsewhere in the file | f-string |
| 5 | Graphical lasso | Reader: default value `np.finfo(np.float64).eps` | Same |
| 6 | PLS, power method | Reader: a `for` statement elsewhere in the file | `try`/`except` |
| 7 | Dictionary learning | Reader: keyword-only parameter without a default | Same |
| 8 | Factor rotation | Missing type note on `components` | Same |
| 9 | FastICA, parallel | Reader: a decorator elsewhere in the file | Unknown call: `_sym_decorrelation` |
| 10 | NMF, coordinate descent | Reader: a decorator elsewhere in the file | Missing type note on `H` |
| 11 | NMF, multiplicative update | Reader: a decorator elsewhere in the file | Unknown call: `time.time` |
| 12 | Bagging | Call that forwards `**kwargs` | Same |
| 13 | Spatial median | Missing type note on `X` | Same |
| 14 | SMACOF | Reader: a decorator elsewhere in the file | Unknown call: `check_symmetric` |
| 15 | t-SNE | Reader: a decorator elsewhere in the file | Call that forwards `*args` and `**kwargs` |
| 16 | Randomized range finder | Reader: keyword-only parameter without a default | Same |

"Reader" means Pythia stops while loading the file, before it analyzes the loop. That happened for 12 of the 16. In 8 of those 12 the trigger was in another part of the file.

## What stands in the way beyond the first stop

None of the 130 parameters of the 16 functions has a type annotation. Pythia needs them, so passing the reader would not be enough. The groups below come from reading each function's source, not from running Pythia on repaired code.

| Group | Loops | What it suggests |
|---|---|---|
| Only reader problems, missing type notes and unknown calls were found | 1, 2, 8, 9, 10, 11, 13, 14 | Notes and small helper functions may be enough. Not tested yet |
| f-strings, used only in progress messages | 3, 4 | A gap in this version. Its list of unsupported features does not mention it |
| A feature Pythia's own documentation lists as unsupported: `try`, `with`, generator expression, or forwarding `*args`/`**kwargs` | 5, 6, 12, 15 | The code must be restructured, or Pythia extended |
| A built-in function that Pythia lists as "not yet supported": `locals()` or `hasattr()` | 7, 16 | Same as above, but the authors describe these as possible to add |

Acceptance would still not mean correct recovery. Several of these functions change their input arrays in place, and earlier tests showed Pythia does not save such changes.

## How we know the script is not the cause

- **Known-good programs pass.** For the five programs already in this repository (two linear regressions, forest, Gaussian mixture and neural network), the script produces files identical to the stored ones.
- **One change at a time.** The script starts from an accepted regression loop and adds one feature per run. Removing the annotations, adding an f-string, calling `np.sqrt`, or adding an unrelated decorated function elsewhere in the file is each enough for a rejection. A `break`, a `for`/`else`, a `print` with `%` and an unrelated class are accepted.
- **Fixed inputs.** The script checks the Pythia files against revision 7105170, checks the scikit-learn archive's SHA-256, and confirms that the rule still finds exactly these 16 loops.

The run used Python 3.12.3, while the repository's Docker image has 3.12.16. No training was run and no checkpoint was written.

## Reproduce

```
pip install networkx==3.6.1 black==26.3.1
python check.py PYTHIA_DIR scikit_learn-1.5.0.tar.gz
```

Use Python 3.12, a checkout of Pythia 7105170 without line-ending conversion, and the [scikit-learn 1.5.0 source archive](https://files.pythonhosted.org/packages/bf/8a/06e499bca463905000f50e461c9445e949aafdd33ea3b62024aa2238b83d/scikit_learn-1.5.0.tar.gz). Full messages are in [results/as-written.json](results/as-written.json). Scikit-learn's code is not copied into this repository.
