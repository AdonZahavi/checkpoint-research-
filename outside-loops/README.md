# Does Pythia work on training loops it was not written for?

1. **The current Pythia accepts 0 of 16 scikit-learn loops as published** (`check.py`, first part below).
2. **Pythia 1.5 accepts all 16 unchanged, and all 128 crash tests recovered correctly** (`crash_test.py`, [second part](#crash-tests-with-pythia-15)).
3. **On 16 loops from three libraries it had not seen, Pythia 1.5 was right for 14.** After two general repairs it is right for all 16 ([last part](#crash-tests-on-three-libraries-pythia-15-had-not-seen)).

## The current Pythia

**As published, 0 of 16 scikit-learn loops are accepted by Pythia 7105170.** This is the first step of a longer test. It shows that unprepared library code does not pass. It does not show that Pythia cannot handle these methods, because most rejections happen before Pythia studies the loop.

The 16 loops are every loop in scikit-learn 1.5.0 that meets a written rule, fixed before Pythia saw any of them: a top-level function outside the tests and bundled packages, with an outermost `for` over `range(...)` whose range names an iteration count (`iter`, `epoch`, `n_estimators`, `n_stages`, `n_steps` or `n_boost`). Nobody picked them by hand. The only change was the `# type: int` marker that tells Pythia which loop to checkpoint, made in a temporary copy.

### Why each loop was rejected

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

### What stands in the way beyond the first stop

None of the 130 parameters of the 16 functions has a type annotation. Pythia needs them, so passing the reader would not be enough. The groups below come from reading each function's source, not from running Pythia on repaired code.

| Group | Loops | What it suggests |
|---|---|---|
| Only reader problems, missing type notes and unknown calls were found | 1, 2, 8, 9, 10, 11, 13, 14 | Notes and small helper functions may be enough. Not tested yet |
| f-strings, used only in progress messages | 3, 4 | A gap in this version. Its list of unsupported features does not mention it |
| A feature Pythia's own documentation lists as unsupported: `try`, `with`, generator expression, or forwarding `*args`/`**kwargs` | 5, 6, 12, 15 | The code must be restructured, or Pythia extended |
| A built-in function that Pythia lists as "not yet supported": `locals()` or `hasattr()` | 7, 16 | Same as above, but the authors describe these as possible to add |

Acceptance would still not mean correct recovery. Several of these functions change their input arrays in place, and earlier tests showed Pythia does not save such changes.

### How we know the script is not the cause

- **Known-good programs pass.** For the five programs already in this repository (two linear regressions, forest, Gaussian mixture and neural network), the script produces files identical to the stored ones.
- **One change at a time.** The script starts from an accepted regression loop and adds one feature per run. Removing the annotations, adding an f-string, calling `np.sqrt`, or adding an unrelated decorated function elsewhere in the file is each enough for a rejection. A `break`, a `for`/`else`, a `print` with `%` and an unrelated class are accepted.
- **Fixed inputs.** The script checks the Pythia files against revision 7105170, checks the scikit-learn archive's SHA-256, and confirms that the rule still finds exactly these 16 loops.

The run used Python 3.12.3, while the repository's Docker image has 3.12.16. No training was run and no checkpoint was written.

### Reproduce

```
pip install networkx==3.6.1 black==26.3.1
python check.py PYTHIA_DIR scikit_learn-1.5.0.tar.gz
```

Use Python 3.12, a checkout of Pythia 7105170 without line-ending conversion, and the [scikit-learn 1.5.0 source archive](https://files.pythonhosted.org/packages/bf/8a/06e499bca463905000f50e461c9445e949aafdd33ea3b62024aa2238b83d/scikit_learn-1.5.0.tar.gz). Full messages are in [results/as-written.json](results/as-written.json). Scikit-learn's code is not copied into this repository.

## Crash tests with Pythia 1.5

[Pythia 1.5](../pythia-1.5/README.md) is our separate version. The loops run through scikit-learn's public API, or through the function itself for loops 2 and 8. No line of scikit-learn is changed.

A process is killed with SIGKILL right after a save. A new process runs the same script again. It passes only if it continued from that save and gives the original result byte for byte. Each loop is killed after the first save, halfway, before the last save and after the last save. This is done in two settings: training that stops by itself, and training that runs every planned update. For bagging and the range finder the two settings are the same.

"Locals" is the paper's simple baseline: save every variable assigned in the function, but not its arguments. The original rewriter (`naive` mode) leaves them out too: for the two NMF loops its list does not contain W or H. "Locals and arguments" saves both. "Without the scikit-learn table" is Pythia 1.5 with its handwritten list of scikit-learn functions emptied, so that it only knows NumPy, SciPy and Python itself. "Manual" is the list in `manual_state.py`, committed before Pythia 1.5 existed, for the 8 loops of the random draw. The numbers are bytes per save, averaged over three seeds, for training that stops by itself.

| # | Method | Pythia 1.5 | Earlier, comparing version | Without the scikit-learn table | Locals | Locals and arguments | Manual |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Affinity propagation | 378,250 | 378,371 | 378,250 | 565,189 | 748,002 | 378,509 |
| 2 | Bistochastic scaling | 19,348 | 19,432 | 19,348 | 19,824 | 39,063 | – |
| 3 | K-means, Elkan | 124,735 | 122,370 | 232,805 | 122,461 | 230,552 | 121,516 |
| 4 | K-means, Lloyd | 13,487 | 13,648 | 124,108 | 13,743 | 121,834 | – |
| 5 | Graphical lasso | 9,838 | 9,664 | 11,690 | 7,768 | 9,650 | 5,527 |
| 6 | PLS, power method | 1,107 | 1,189 | 1,107 | 2,256 | 16,727 | – |
| 7 | Dictionary learning | 19,571 | 9,410 | 19,571 | 6,709 | 17,192 | – |
| 8 | Factor rotation | 5,881 | 5,910 | 5,881 | 12,497 | 17,345 | 1,075 |
| 9 | FastICA, parallel | 3,075 | 602 | 3,075 | 610 | 29,499 | – |
| 10 | NMF, coordinate descent | 12,412 | 8,019 | 14,963 | **wrong recovery** | 51,112 | 7,943 |
| 11 | NMF, multiplicative update | 8,006 | 8,062 | 8,006 | **wrong recovery** | 46,540 | 7,986 |
| 12 | Bagging | 36,566 | 18,813 | 36,566 | 31,855 | 47,039 | – |
| 13 | Spatial median | 220 | 305 | 220 | 266 | 20,307 | 266 |
| 14 | SMACOF | 78,303 | 44,332 | 78,303 | 130,947 | 133,699 | – |
| 15 | t-SNE | 31,848 | 1,977 | 31,848 | 2,630 | 30,825 | – |
| 16 | Randomized range finder | 15,500 | 13,031 | 143,711 | 16,477 | 147,254 | 13,023 |

- **Correctness:** Pythia 1.5 recovered in 128 of 128 crashes and Locals in 112 of 128. In both NMF loops Locals silently gives a wrong model, because the matrix W is an argument. Locals and arguments recovered in all 128.
- **The scikit-learn table is not needed for correctness, but it matters for size.** Without it Pythia 1.5 still recovered in
  128 of 128 crashes. K-means and the range finder then write their input data too and grow up to 9 times.
- **Size:** where Locals is correct, Pythia 1.5 is smaller for 8 of 14 loops (2 to 53% smaller) and larger for 6. t-SNE is the
  worst, 12 times as large: the function that computes the gradient is an argument, so Pythia 1.5 can't read it before the
  loop and assumes that it changes everything it receives.
- **The earlier version was smaller but not static.** Up to commit 928e5dd, Pythia 1.5 chose the names before the loop, and then
  compared the contents of arguments at every save and wrote only what had changed. This version decides everything before
  the first update, as the original does. The earlier results are in the files `*-comparing.json`.
- **A repair:** the first static version (commit 7519e2c) restored a method or a `functools.partial` that was given as an argument without
  the object inside it, and could then continue with a wrong result. None of the loops here showed it. It is repaired, and
  `test_given_functions.py` tests it.
- **Other versions:** the result files also hold the strict version and the one that reads its inputs, see [the comparison](../pythia-1.5/VERSIONS.md).
- **A correction:** our test used to save NumPy's random generator for Locals too, which the paper's Locals does not. Loops 5 and 7
  are about 2,600 bytes smaller for Locals now. The earlier version was therefore smaller than Locals for 11 of 14 loops, not 12.
- **Against the manual list:** about equal for loops 1, 3 and 11, 1.1 to 1.8 times as large for 5, 10, 13 and 16, and 5.5 times for 8.

The test can fail. Leaving one name out of a manual list was noticed for 28 of the 32 names. The other four had no visible effect in these runs: three K-means arrays, and `d_gap` in graphical lasso, which is used only in a warning.

What this does not show:

- The rules for NumPy, SciPy and method names were written while looking at these 16 loops, so this is not a test on unseen code. The next section is.
- Data sets are small, and everything ran on one thread. With several threads K-means itself is not repeatable to the last bit.
- Time is measured in [sklearn-rebuilt](../sklearn-rebuilt/README.md). The manual list has had only one reader.

```
pip install numpy==1.26.4 scipy==1.17.1 scikit-learn==1.5.0
python crash_test.py
```

This needs Linux and takes about a minute. All records are in [results/crash-test.json](results/crash-test.json).

## Crash tests on three libraries Pythia 1.5 had not seen

Pythia 1.5 was frozen (commit 1ab78dd). The same written rule then found 59 loops in POT, scikit-image and
statsmodels. A fixed random order chose 16, listed in `cases_unseen.py` before Pythia 1.5 read any of them.

**The frozen version was right for 14 of 16.** The two failures were general gaps, not library-specific ones:

- **Loop 10, silently wrong:** the function writes into an array of its caller. The restored values went into a
  new array, so the caller's array was not updated. The paper's Locals has the same problem.
- **Loop 14, stopped at the first save:** one argument is a `lambda`, which Python cannot write to a file.

**After repairing both, Pythia 1.5 recovered in 124 of 124 crashes on all 16.** With the present version it is 123 of 123: on the computer of the newest run
loop 4 stops by itself after two updates instead of four. That second result is not on unseen
code any more. The [test across scikit-learn](../sklearn-wide/README.md) is a newer one on code that was kept aside. The first result is kept in `results/crash-test-unseen-first.json`.

Bytes per save, averaged over three seeds, for training that stops by itself. The present version is smaller than Locals for 6
of the 15 loops where Locals is correct, the earlier one was for all 15:

| # | Function | Frozen version | Earlier, comparing version | Pythia 1.5 now | Locals | Locals and arguments |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `barycenter_unbalanced_sinkhorn` (POT) | 10,653 | 9,735 | 20,470 | 14,244 | 22,547 |
| 2 | `sampled_gromov_wasserstein` (POT) | 12,849 | 6,090 | 15,169 | 16,106 | 22,802 |
| 3 | `_barycenter_sinkhorn_log` (POT) | 11,640 | 3,246 | 13,911 | 3,782 | 12,077 |
| 4 | `semirelaxed_fgw_barycenters` (POT) | 8,765 | 4,037 | 15,205 | 8,516 | 9,396 |
| 5 | `_LR_Dysktra` (POT) | 3,142 | 1,262 | 5,763 | 1,419 | 3,435 |
| 6 | `_convolutional_barycenter2d_log` (POT) | 31,117 | 22,975 | 31,583 | 37,618 | 43,873 |
| 7 | `_fit_tau_iterative` (statsmodels) | 178 | 216 | 221 | 700 | 1,083 |
| 8 | `_convolutional_barycenter2d_debiased_log` (POT) | 33,193 | 25,050 | 33,660 | 39,696 | 45,951 |
| 9 | `gls` (statsmodels) | 18,932 | 15,951 | 26,911 | 33,598 | 33,659 |
| 10 | `_iterate_gray_func` (scikit-image) | **wrong** | 13,249 | 13,195 | **wrong** | **wrong** |
| 11 | `nearest_matrix_margins` (statsmodels) | 461 | 471 | 656 | 646 | 924 |
| 12 | `averaged_sgd_entropic_transport` (POT) | 5,613 | 3,089 | 5,400 | 3,373 | 6,195 |
| 13 | `unmix` (POT) | 4,548 | 3,691 | 10,462 | 4,281 | 8,614 |
| 14 | `_spg_optim` (statsmodels) | **cannot save** | 3,056 | 5,984 | 3,893 | **cannot save** |
| 15 | `_convolutional_barycenter2d` (POT) | 24,944 | 12,680 | 21,304 | 35,537 | 41,792 |
| 16 | `sgd_entropic_regularization` (POT) | 5,658 | 3,183 | 5,452 | 3,795 | 6,576 |

```
pip install POT==0.9.5 scikit-image==0.24.0 statsmodels==0.14.6
python crash_test.py --unseen
```
