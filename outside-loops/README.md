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

| # | Method | Pythia 1.5 | Without the scikit-learn table | Locals | Locals and arguments | Manual |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Affinity propagation | 378,371 | 378,371 | 565,206 | 748,019 | 378,526 |
| 2 | Bistochastic scaling | 19,432 | 19,432 | 19,832 | 39,071 | – |
| 3 | K-means, Elkan | 122,370 | 122,380 | 122,478 | 230,569 | 121,533 |
| 4 | K-means, Lloyd | 13,648 | 13,658 | 13,751 | 121,851 | – |
| 5 | Graphical lasso | 9,664 | 9,687 | 10,076 | 11,958 | 7,835 |
| 6 | PLS, power method | 1,189 | 1,189 | 2,264 | 16,735 | – |
| 7 | Dictionary learning | 9,410 | 9,410 | 9,304 | 19,753 | – |
| 8 | Factor rotation | 5,910 | 5,910 | 12,505 | 17,353 | 1,083 |
| 9 | FastICA, parallel | 602 | 602 | 618 | 29,507 | – |
| 10 | NMF, coordinate descent | 8,019 | 8,019 | **wrong recovery** | 51,120 | 7,951 |
| 11 | NMF, multiplicative update | 8,062 | 8,062 | **wrong recovery** | 46,548 | 7,994 |
| 12 | Bagging | 18,813 | 18,813 | 31,862 | 47,047 | – |
| 13 | Spatial median | 305 | 305 | 271 | 20,315 | 271 |
| 14 | SMACOF | 44,332 | 44,332 | 130,964 | 133,716 | – |
| 15 | t-SNE | 1,977 | 1,977 | 2,638 | 30,833 | – |
| 16 | Randomized range finder | 13,031 | 13,211 | 16,487 | 147,273 | 13,031 |

- **Correctness:** Pythia 1.5 recovered in 128 of 128 crashes and Locals in 112 of 128. In both NMF loops Locals silently gives a wrong model, because the matrix W is an argument. Locals and arguments recovered in all 128.
- **The scikit-learn table is not needed for correctness.** Without it Pythia 1.5 still recovered in 128 of 128 crashes, and no checkpoint grew by more than 2%. An argument that an unknown function might change is compared with its old value and written only if it did change.
- **Size:** compared with Locals where Locals is correct, Pythia 1.5 is smaller for 12 of 14 loops (from under 1% to 66% smaller) and slightly larger for two: loop 7 by 106 bytes and loop 13 by 34 bytes.
- **Against the manual list:** about equal for loops 1, 3, 10, 11, 13 and 16 (at most 1% or 34 bytes larger), and 1.2 and 5.5 times as large for 5 and 8.

The test can fail. Leaving one name out of a manual list was noticed for 28 of the 32 names. The other four had no visible effect in these runs: three K-means arrays, and `d_gap` in graphical lasso, which is used only in a warning.

What this does not show:

- The rules for NumPy, SciPy and method names were written while looking at these 16 loops, so this is not a test on unseen code. The next section is.
- Data sets are small, and everything ran on one thread. With several threads K-means itself is not repeatable to the last bit.
- Time was not studied. The manual list has had only one reader.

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

**After repairing both, Pythia 1.5 recovered in 124 of 124 crashes on all 16.** That second result is not on unseen
code any more. The [test across scikit-learn](../sklearn-wide/README.md) is a newer one on code that was kept aside. The first result is kept in `results/crash-test-unseen-first.json`.

Bytes per save, averaged over three seeds, for training that stops by itself:

| # | Function | Frozen version | Pythia 1.5 now | Locals | Locals and arguments |
|---:|---|---:|---:|---:|---:|
| 1 | `barycenter_unbalanced_sinkhorn` (POT) | 10,653 | 9,735 | 14,252 | 22,555 |
| 2 | `sampled_gromov_wasserstein` (POT) | 12,849 | 6,090 | 16,114 | 22,810 |
| 3 | `_barycenter_sinkhorn_log` (POT) | 11,640 | 3,246 | 3,790 | 12,085 |
| 4 | `semirelaxed_fgw_barycenters` (POT) | 8,765 | 4,037 | 8,524 | 9,404 |
| 5 | `_LR_Dysktra` (POT) | 3,142 | 1,262 | 1,427 | 3,443 |
| 6 | `_convolutional_barycenter2d_log` (POT) | 31,117 | 22,975 | 37,626 | 43,881 |
| 7 | `_fit_tau_iterative` (statsmodels) | 178 | 216 | 708 | 1,091 |
| 8 | `_convolutional_barycenter2d_debiased_log` (POT) | 33,193 | 25,050 | 39,704 | 45,959 |
| 9 | `gls` (statsmodels) | 18,932 | 15,951 | 33,624 | 33,680 |
| 10 | `_iterate_gray_func` (scikit-image) | **wrong** | 13,249 | **wrong** | **wrong** |
| 11 | `nearest_matrix_margins` (statsmodels) | 461 | 471 | 654 | 932 |
| 12 | `averaged_sgd_entropic_transport` (POT) | 5,613 | 3,089 | 3,381 | 6,203 |
| 13 | `unmix` (POT) | 4,548 | 3,691 | 4,289 | 8,622 |
| 14 | `_spg_optim` (statsmodels) | **cannot save** | 3,056 | 3,901 | **cannot save** |
| 15 | `_convolutional_barycenter2d` (POT) | 24,944 | 12,680 | 35,545 | 41,800 |
| 16 | `sgd_entropic_regularization` (POT) | 5,658 | 3,183 | 3,803 | 6,584 |

```
pip install POT==0.9.5 scikit-image==0.24.0 statsmodels==0.14.6
python crash_test.py --unseen
```
