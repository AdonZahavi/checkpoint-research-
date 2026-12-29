# Test 9: the ten loops, written down before the first try

Written 2026-12-28 21:51 +0200. Nothing of these libraries had been run with Pythia 1.5, and only the names and lines of the loops had been listed.

Libraries: hmmlearn 0.3.3, MiniSom 2.3.6, mlxtend 0.23.4, TensorLy 0.10.0.
Rule: `for` loops over updates of a training, in Python with NumPy, and no two loops for the same kind of model.

| | Library | Function | Line | Model |
|---|---|---|---|---|
| 1 | hmmlearn | `base._AbstractHMM.fit` | 484 | Hidden Markov model |
| 2 | MiniSom | `MiniSom.train` | 536 | Self-organising map, one row at a time |
| 3 | MiniSom | `MiniSom.train_batch_offline` | 602 | Self-organising map, all rows |
| 4 | mlxtend | `Perceptron._fit` | 79 | Perceptron |
| 5 | mlxtend | `SoftmaxRegression._fit` | 148 | Softmax regression |
| 6 | mlxtend | `MultiLayerPerceptron._fit` | 151 | Neural network |
| 7 | mlxtend | `Kmeans._fit` | 95 | K-means |
| 8 | TensorLy | `parafac` | 405 | CP decomposition |
| 9 | TensorLy | `robust_pca` | 106 | Robust PCA |
| 10 | TensorLy | `CPRegressor.fit` | 93 | Regression with a CP weight tensor |

A loop that is refused or wrong stays in the list.
