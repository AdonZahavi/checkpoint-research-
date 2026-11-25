# Checkpoint research

This repository extends the evaluation of [Pythia](https://github.com/elazarg/pythia) to standalone linear regression. We test which variables its static analysis selects for recovery, whether interrupted training reaches the same coefficients as uninterrupted training, and how checkpoint size changes with the dataset.

## Linear regression

The experiment compares full-batch gradient descent with a momentum variant. At eight features, Pythia selected the weights for ordinary descent (259 bytes per checkpoint) and both the weights and velocity for momentum (356 bytes). Those sizes held across 128, 1,024, and 8,192 training examples. At 8,192 examples, the naïve baseline used 65,930 and 66,027 bytes respectively.

The experiment uses the original Pythia analyzer at revision `7105170`. To reproduce it with PowerShell and Docker Desktop running Linux containers, run this from the repository root:

```powershell
./linear-regression-lab/run.ps1
```

[Experiment design and setup](linear-regression-lab/README.md) · [Training loop](linear-regression-lab/gradient.py) · [Recovery checks](linear-regression-lab/verify.py) · [Recorded measurements](linear-regression-lab/output/results.json)
