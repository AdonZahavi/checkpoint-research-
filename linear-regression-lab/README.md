# Linear regression checkpoint experiment

Run `./run.ps1` in PowerShell with Docker Desktop running Linux containers. The first build downloads a pinned source archive and the image dependencies. Subsequent experiments run offline. The script uses a private image and writes results under `output/`. All training and analysis take place locally. The build compiles Pythia's own `scripts/snapshot.so` inside the image because its Linux runtime imports that library on startup. The selective and Locals modes exercised here work without CRIU.

## What the analyzer can see

Pythia builds its library model by parsing the bundled `typeshed_mini` directory. At the tested revision it covers builtins, collections, typing, and selected NumPy operations. The signatures also describe heap effects. For example, the NumPy stub marks a dot product as producing a fresh result and a transpose as sharing the source buffer. These details matter when deciding which changed data can be observed on restart. An incomplete effect declaration can hide a mutation.

Two small probes in `verify.py` run in ordinary Python first, then go through the same instrumentation driver as the benchmark. NumPy 1.26.4 executes `np.copy(x)`. Scikit-learn 1.5.0 fits and predicts using `LinearRegression`. In the pinned analyzer, the copy call and the estimator constructor both fail during call binding with `Expected Overloaded type, got BOT`. The full suite records both diagnostics.

The local workaround keeps dataset loading, preprocessing, prediction checks, and the independent least-squares solver in the driver. The two analyzed kernels use typed NumPy inputs, explicit updates, and supported array operations. This preserves the actual optimization loop for analysis. The selected variables come from Pythia. The expected sets in the test only check the generated output.

[Pythia type system](https://github.com/elazarg/pythia/blob/7105170f6c35fb14ce2ec9806160c1ecb4b1c102/pythia/type_system.py) · [Validator and effect assumptions](https://github.com/elazarg/pythia/blob/7105170f6c35fb14ce2ec9806160c1ecb4b1c102/pythia/validate.py) · [NumPy signatures](https://github.com/elazarg/pythia/blob/7105170f6c35fb14ce2ec9806160c1ecb4b1c102/typeshed_mini/numpy.pyi)

## Reproduce and inspect

1. Read `gradient.py` and `momentum.py` for the two full-batch training loops. Each takes the same design matrix, including an intercept column, targets, update count, and learning rate.
2. After a run, compare the generated `analyze.py` and `naive.py` in each `output/generated/` subdirectory. Selective recovery saves the coefficients and, for momentum, the velocity. The naïve mode also saves the residual, gradient, and step variable. Both generated modes use Pythia's own saved iterator.
3. Inspect `output/results.json` for recovery attempts, numerical errors against NumPy least squares, raw checkpoint sizes, and elapsed times. Each interruption runs in a real child process using the upstream fuel mechanism. The subsequent process reloads the same inputs. A trace verifies the exact sequence of update indices, including replay of the update interrupted before commit. Both checkpoint modes must reproduce the original coefficients exactly.

## Measurement interpretation

The synthetic scaling sweep varies sample count at eight features, then varies feature count at 1,024 samples. Each configuration runs five times for 12 updates at a checkpoint interval of one. The reported sizes include Python serialization and iterator state. The eight-feature selective checkpoint measured 259 bytes for plain descent and 356 bytes with momentum across all three sample counts. The real dataset is scikit-learn's bundled diabetes regression data. Its purpose here is to check numerical agreement and recovery on real inputs.

Wall times include single-threaded CPU training and in-memory filesystem writes. Restart worker times also include process startup, reloading inputs, tracing, and the remaining training updates. These measurements cover process interruption while the container stays alive. Storage-device latency, host or container loss, process memory deltas, and VM snapshots are outside this experiment.
