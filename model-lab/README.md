# Random forest, Gaussian mixture, and small MLP

Can selective checkpointing reduce storage or training time while reproducing the complete trained model after process interruption? All three benchmarks generate selective and naïve Python using the same unchanged Pythia revision, `7105170`. Original, selective, and naïve runs share the same mathematical implementation and inputs.

## Results for the original named training loops

The [source-layout audit](STYLE-AUDIT.md) reruns these workloads with alternative implementations, adds a manual checkpoint baseline, and reports failures of selective instrumentation. The large MLP time saving below applies to the named loop. The packed MLP and GMM each saved just two bytes against Locals. Moving bootstrap counts into the forest loop increased the forest saving to about 49 KB.

All 150 restart scenarios reproduced the complete uninterrupted model and its held-out predictions exactly. These included 144 scheduled interruption scenarios and six forced process kills across the two checkpoint modes. We timed 648 uninterrupted fits across the three modes, three synthetic dataset sizes, one real dataset per model, and three seeds.

On the largest synthetic dataset (6,144 training examples and 2,048 held out), the results were:

| Model | Mean bytes per checkpoint, naïve → selective | Median training time without checkpoints | Median training time, naïve → selective | Median paired change in training time |
|---|---:|---:|---:|---:|
| Random forest | 29,067 → 29,063 | 111 ms | 185 → 194 ms | 4.6% slower |
| GMM | 148,194 → 649 | 47 ms | 114 → 109 ms | 6.7% faster |
| Small MLP | 1,672,855 → 1,555 | 34 ms | 249 → 134 ms | 44.7% faster |

The last column compares selective and naïve runs with the same seed and repetition before taking the median. It can differ from dividing the displayed medians. These times cover training with periodic saves. They do not measure how long a restart takes.

- **Forest.** Each new tree adds to the ensemble. Both modes retained all completed trees and differed by only four bytes per save. The middle half of paired timing ratios on the largest dataset ranged from 0.99 to 1.08, spanning a tie. [Forest measurements](output/forest.json)
- **GMM.** Each update calculates a probability for every training example and component. The next update can recalculate those probabilities from the weights, means, and variances. Selective checkpoints stayed at 649 bytes across all three synthetic sizes. At the smallest size the median paired run was 8.7% slower despite the space saving. [GMM measurements](output/gmm.json)
- **MLP.** The next epoch needs both layers' weights and biases. It can recalculate each example's activations and gradients. Selective checkpoints stayed at 1,555 bytes across all three synthetic sizes. The median paired time saving grew from 3.9% at the smallest size to 44.7% at the largest. [MLP measurements](output/mlp.json)

## Workloads and checkpoint boundaries

| Workload | One checkpoint follows | Numerical control |
|---|---|---|
| [Random forest](forest.py) | One completed binary classification tree, up to depth six. Each tree uses bootstrap counts and a random subset of candidate features per split. A fixed seed per tree makes replay deterministic. The saved ensemble contains numeric node tables. | Held-out class probabilities compared with scikit-learn's RandomForestClassifier using the same seeds, bootstrap policy, depth, and feature selection. |
| [GMM](gmm.py) | One expectation-maximization update for three Gaussian components with diagonal covariances. Responsibilities use log-space normalization. | All weights, means, diagonal variances, and held-out responsibilities compared with scikit-learn's GaussianMixture initialized to the same parameters and run for the same number of iterations. |
| [Small MLP](mlp.py) | One full-batch update of a 16-unit tanh hidden layer and binary sigmoid output. Both layers have biases. | Every weight and bias gradient compared with a centered numerical derivative of binary cross-entropy on a small batch. A second numerical calculation trains for four full updates and compares all resulting parameters. The suite also checks falling training loss and reports held-out accuracy and log loss. |

### Library compatibility

Pythia analyzes each marked outer training loop. The project already recognizes the `@new` effect annotation on a typed helper. We use this at explicit boundaries where the analyzer lacks library descriptions: each helper must leave its inputs unchanged and return independently owned storage. Our [runtime identity decorator](effects.py) leaves Python execution unchanged. Checkpoint names are inferred by Pythia.

For the forest, scikit-learn fits **one tree** inside a helper. Bootstrap draws and estimator internals are local to that helper. Its returned node table owns its data. For the GMM, responsibilities and centered covariance reductions use SciPy/NumPy helpers. For the MLP, the explicit forward and backward passes use small tanh, sigmoid, and column-sum helpers. [Contract checks](boundary_checks.py) test these six helpers for deterministic fresh results, disjoint memory, and unchanged input arrays on the benchmark cases. These tests cover the supplied helper implementations and inputs. Direct instrumentation of a monolithic estimator's `fit()` and recovery during an unfinished tree or native call are outside the experiment.

## Protocol

- The original trainer is the numerical reference and no-checkpoint timing baseline. The repository's naïve baseline saves assigned locals in the marked function (excluding parameters). The selective mode saves the analyzer's inferred names. Both use the upstream writer, iterator handling, protocol-5 pickle, and a checkpoint every update.
- Synthetic datasets contain 256, 2,048, or 8,192 total examples and eight features. Forest and MLP use noisy moons with six nuisance features. GMM uses three overlapping Gaussian populations. Real data are bundled breast cancer classification data for forest/MLP and iris for GMM. Each of three seeds (11, 29, 47) controls data, a stratified 75/25 split, and initialization. Scaling is fitted on training data. These are repeated splits of the same real dataset.
- Forest trains 20 trees, GMM performs 15 EM updates, and MLP trains for 35 epochs. Each model/data/seed cell has a warmup per mode and six timed repetitions per mode, one for every ordering of the three modes. Training time includes synchronous checkpoint writes and Pythia's per-step log. Preparation, instrumentation, accuracy checks, and imports precede or follow timing.
- Checkpoint bytes come from actual serialized payloads. The Linux Docker volume stores checkpoint files across worker restarts, with the default upstream fsync behavior. Wall times are local end-to-end training times measured on a single BLAS thread. The 18 timings per dataset and mode are repeated measurements over three seeds; they are not 18 independent datasets. Raw paired trials and interquartile ranges are included.
- On real data and the 2,048-example synthetic case, each seed and each checkpoint mode is interrupted before its first durable update, at the midpoint, before its last commit, and twice in one run. Each restart uses a new Python process and reloads the same input arrays. The observer checks the exact replayed iteration sequence and the runtime's restore message. It checks the return container and all array shapes, dtypes, values, and held-out predictions (including every forest node table in the state). Interruptions use Pythia's fuel mechanism just before a commit write.
- A separate hard-stop test kills the worker process with SIGKILL just before starting the middle update on real data for both checkpoint modes. It checks that a durable checkpoint exists and runs the same fresh-process state, iteration, and prediction comparisons. These cases exercise loss of the training process with intact local storage.

## Reproduce

Run `./model-lab/run.ps1` from the repository root with Docker Desktop and PowerShell. The first build uses the pinned upstream archive and image configuration from the linear regression lab. Experiments run offline. Temporary checkpoints live on an anonymous Linux volume that Docker removes after completion. Allow a few minutes for fresh Python processes to load their dependencies. Results, generated source, and numerical comparisons are stored under [output](output).
