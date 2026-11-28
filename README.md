# Checkpoint research

This repository extends the evaluation of [Pythia](https://github.com/elazarg/pythia) to standalone linear regression, random forests, Gaussian mixtures, and a small neural network. We test which variables its static analysis selects, whether interrupted training reconstructs the same model, and how checkpoint size and training time change with the dataset.

## Random forest, GMM, and small MLP

[Benchmark design, results, and reproduction](model-lab/README.md). Run `./model-lab/run.ps1` in PowerShell with Docker Desktop running Linux containers.

## Linear regression

The experiment compares full-batch gradient descent with a momentum variant. At eight features, Pythia selected the weights for ordinary descent (259 bytes per checkpoint) and both the weights and velocity for momentum (356 bytes). Those sizes held across 128, 1,024, and 8,192 training examples. At 8,192 examples, the naïve baseline used 65,930 and 66,027 bytes respectively.

The experiment uses the original Pythia analyzer at revision `7105170`. To reproduce it with PowerShell and Docker Desktop running Linux containers, run this from the repository root:

```powershell
./linear-regression-lab/run.ps1
```

[Experiment design and setup](linear-regression-lab/README.md) · [Training loop](linear-regression-lab/gradient.py) · [Recovery checks](linear-regression-lab/verify.py) · [Recorded measurements](linear-regression-lab/output/results.json)
