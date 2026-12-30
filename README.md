# Selective checkpointing for Python training loops

How much training state does a program need to save to resume after a crash? This repository evaluates [Pythia](https://github.com/elazarg/pythia), a static analyzer that selects which variables to checkpoint at a marked loop. The experiments cover linear regression, random forests, Gaussian mixture models, and a small neural network.

**Pythia can remove unnecessary data from a checkpoint.** In a linear regression loop, the residual and gradient are useful for updating the weights. Once the update finishes, the next iteration can recalculate both. The Locals baseline saves variables assigned in the training function, while Pythia selects only the weights and the runtime records loop progress.

| Linear regression on 8,192 examples | Locals (bytes per checkpoint) | Pythia (bytes per checkpoint) |
|---|---:|---:|
| Residual and gradient stored in named variables | 65,930 | 259 |
| Same calculation written inline | 261 | 259 |

Both loops produced identical weights. The savings depend on what the existing checkpoint includes. A reduction in checkpoint size does not by itself establish faster training.

## Results and methods

- [Source-layout comparison](model-lab/STYLE-AUDIT.md) covers 13 implementations, including two that the analyzer rejected. For the 11 it supported, Pythia selected the same state as the manual checkpoint. The report includes raw timings, checkpoint sizes, and fresh-process recovery checks.
- [Linear regression](linear-regression-lab/README.md) compares gradient descent with and without momentum and documents the analyzer’s library limitations.
- [Forest, Gaussian mixture and neural network](model-lab/README.md) describes the datasets, model validation, and restart experiments.
- [Meeting presentation](model-lab/report/Pythia%20checkpointing%20-%20paper%20comparison.pptx) compares the original loops using the paper’s checkpoint-size averaging rule and shows the inline regression example.

## Nine more programs and problems found in Pythia (December 2026)

A follow-up adds a decision tree (two layouts), Naive Bayes, logistic and polynomial regression, matrix factorization (ALS), a hidden Markov model, LoRA adapters and a deep Q-network to the same harness, with extra crash tests.

- [All results](RESULTS.md), generated from the result files.
- [The nine programs and the extra tests](docs/NEW-MODELS.md).
- [Problems found in Pythia, with proposals](docs/PROPOSED-PYTHIA-FIXES.md): a crash after the last save can return a wrong model (ALS, K-Means), a change made in one branch at the end of a loop body can be missed, the Locals mode can erase a statement, and three limits without a fix (NumPy views, arguments changed in place, a name saved before it has a value). An experimental patch is applied to a copy and tested; it repairs some programs and breaks three small ones, so it is not for merging. The pinned Pythia is unchanged.
- [Targeted tests](targeted-tests/README.md): early stopping written in several ways (one of them gives wrong results after some crashes) and NumPy's global random generator. Chosen after a quick check had shown the outcomes, so not part of any average or success rate.
- [Outside reviews and our answers](docs/AUDIT-RESPONSE.md), and a [review guide](docs/REVIEW-GUIDE.md).

## Reproduce the experiments

From the repository root, use PowerShell and Docker Desktop configured for Linux containers. The first build downloads and verifies the pinned Pythia source archive and installs the image dependencies. The benchmark containers then run offline. Each command writes its measurements to the corresponding lab’s `output/` directory.

```powershell
./linear-regression-lab/run.ps1
./model-lab/run.ps1
./model-lab/run-style-audit.ps1
```

The experiments use [Pythia revision 7105170](https://github.com/elazarg/pythia/tree/7105170f6c35fb14ce2ec9806160c1ecb4b1c102). The trainers, measurement scripts and recorded results in this repository are the evaluation extension.
