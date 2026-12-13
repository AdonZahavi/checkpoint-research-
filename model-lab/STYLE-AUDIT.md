# How source layout affects Pythia checkpointing

We ran 13 implementations of five training configurations across four model families. The same training calculations can yield very different savings against Locals. Locals serializes assigned names in the marked training function. The programmer can move large temporary arrays outside that scope without changing the model.

## Larger synthetic dataset

Each value is the mean bytes per checkpoint across three seeds after removing the first and last two saves in each run. Means are rounded to the nearest byte. Regression trains on 8,192 rows. The other three families train on 6,144 of 8,192 rows. Time saving is the median paired reduction in elapsed training time relative to Locals. Negative numbers mean Pythia took longer.

| Model and source layout | Locals B | Pythia B | Manual B | Paired time saving |
|---|---:|---:|---:|---:|
| Linear, named residual and gradient | 65,930 | 259 | 259 | −3.1% |
| Linear, inline gradient | 261 | 259 | 259 | −0.9% |
| Momentum, named residual and gradient | 66,027 | 356 | 356 | +4.6% |
| Momentum, inline gradient | 358 | 356 | 356 | −0.3% |
| Forest, named tree | 27,654 | 27,650 | 27,650 | +6.0% |
| Forest, inline tree append | 27,652 | 27,650 | 27,650 | −2.8% |
| Forest, bootstrap counts in the loop | 76,871 | 27,650 | 27,650 | −2.8% |
| GMM, named responsibilities and counts | 148,194 | 649 | 649 | −0.4% |
| GMM, step returns a tuple | 652 | Rejected | 649 | — |
| GMM, step returns a packed array | 597 | 595 | 595 | −4.3% |
| MLP, named activations and gradients | 1,672,855 | 1,555 | 1,555 | +44.5% |
| MLP, step returns a tuple | 1,557 | Rejected | 1,555 | — |
| MLP, step returns a packed array | 1,477 | 1,475 | 1,475 | −5.3% |

For plain regression the middle half of the paired time savings spanned zero in both layouts. For the named MLP it ranged from +37.8% to +52.2%. For the packed MLP it ranged from −6.1% to +0.5%. These intervals describe trial variability. They do not estimate the prevalence of a source layout or the performance of training frameworks in general.

## What changed in the comparison

- Both baselines ran on the same source as Pythia in each row. A fourth mode used the programmer's choice of state with the same upstream AST transformer and checkpoint writer. That reference was specified after the original experiments. For all 11 supported layouts, its generated code was byte-identical to the analyzer's output. Time differences between those two generated programs reflect measurement variability.
- All modes ran on a single-threaded CPU in the same pinned Linux image. Inputs, update counts, seeds, and checkpoint cadence were paired. Synthetic sizes were 2,048 and 8,192; seeds were 11, 29 and 47. Regression ran 12 updates, forest 20 trees, GMM 15 EM steps, and MLP 35 epochs. Every saved mode used the same Linux volume and upstream durable writer. Timing excludes generation, data setup and correctness checks. Earlier regression timings used memory-backed storage.
- After one warmup for each mode, each accepted layout used four balanced run orders per seed and size. With selective instrumentation rejected, the three runnable modes used all six orders. The audit recorded 1,272 timed fits. Layouts were benchmarked in separate blocks. Pair timings within one layout. The raw file includes individual timings, checkpoint byte counts, IQRs and order positions.
- Tuple-returning GMM and MLP helpers ran directly and with Locals and manual checkpoints. Selective generation raised `AssertionError: Expected immutable type, got numpy.ndarray` on both. The alternative packed layout allocates a fresh, homogeneous parameter vector every update. It changes the state representation and its allocation cost. Its checkpoint selects the entire vector. The packed workaround leaves the tuple analyzer limitation visible.
- All runnable versions matched the original named trainer on returned parameter values. Each new helper contract was exercised for fresh memory and unchanged inputs on a test case. A separate one-update check covered every runnable mode. The 111 fresh-process tests exercised three durable checkpoints per saving mode at the smaller synthetic size, seed 11. They checked the checkpoint index, actual resumed iteration sequence and final values against the original named trainer. The 190 historical interruption scenarios form a separate suite.
- Scikit-learn 1.5.0's default dense LinearRegression calls a least-squares solver. The named and inline gradient-descent cases solve the same learning problem through explicit iterative updates. The measurements apply to those loops. [Scikit-learn implementation](https://github.com/scikit-learn/scikit-learn/blob/1.5.0/sklearn/linear_model/_base.py#L620-L626)

## Checks against the paper

We regenerated selective and Locals instrumentation for the upstream empty loop and K-means, checked the generated syntax trees against the repository's scripts, and measured checkpoint sizes in five runs per configuration. These are storage controls for two paper workloads.

| Workload | Paper Pythia / Locals | Local Pythia / Locals |
|---|---:|---:|
| Empty loop, shipped 20-step script (paper describes 100) | 72 / 75 B | 72 / 75 B |
| K-means, paper's 1,000 samples and five clusters | 270 / 9,136 B | 270 / 3,136 B |
| K-means, repository's 3,000 samples and five clusters | Same published row | 270 / 9,136.125 B |

The 3,000-sample setting reproduces Table 2 to the nearest byte. This establishes a way to reproduce the numbers. The authors' historical command remains unknown. The extension tests Locals and an explicit model-state checkpoint. Process and VM snapshots from the paper capture broader execution state and were outside this comparison.

## Reproduce

From the research repository run `./model-lab/run-style-audit.ps1` in PowerShell with Docker Desktop running Linux containers. It uses the pinned upstream image and read-only source mounts. The runner emits [raw trials, saved field names, rejected programs, and restart traces](output/style-audit.json). [Source layouts](style_variants.py) and [benchmark](style_audit.py) show exactly what changed. The layout sample was deliberately chosen to test sensitivity. Establishing typical savings requires independently selected, existing training programs.
