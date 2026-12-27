from checkpoint import persist
import sys
import numpy as np
import argparse


def append_int(a: np.ndarray, n: int) -> np.ndarray:
    return np.append(a, n)


def get_float(array: np.ndarray, idx) -> float:
    res = array[idx]
    return res


def log(idx: int, k: int) -> None:
    print(f"{idx} / {k}", end="\r", flush=True, file=sys.stderr)


def run(features: np.ndarray, target: np.ndarray, k: int) -> np.ndarray:
    """Select k features from features using target as the target variable with predictable memory usage"""
    [
        S,
        X,
        X_allocated,
        X_data,
        X_mean,
        X_standardized,
        X_std,
        _,
        available_grad_values,
        available_indices,
        available_mask,
        best_feature_idx,
        best_grad_value,
        best_relative_idx,
        error,
        grad,
        gradient,
        i,
        idx,
        j,
        learning_rate,
        max_X_cols,
        n_cols,
        n_features,
        n_samples,
        prediction,
        predictions,
        residual,
        selected_count,
        selected_features,
        theta,
        theta_view,
        total,
        y,
    ] = (None,) * 34
    n_samples, n_features = features.shape
    S = np.full(k, -1, int)
    selected_count = 0
    prediction = np.zeros((n_samples, 1))
    available_mask = np.ones(n_features, bool)
    max_X_cols = min(k, n_features) + 1
    X_allocated = np.zeros((n_samples, max_X_cols))
    theta = np.zeros(max_X_cols)
    with persist.Loader(__file__, locals()) as transaction:
        if transaction:
            [
                S,
                X,
                X_allocated,
                X_data,
                X_mean,
                X_standardized,
                X_std,
                _,
                available_grad_values,
                available_indices,
                available_mask,
                best_feature_idx,
                best_grad_value,
                best_relative_idx,
                error,
                grad,
                gradient,
                i,
                idx,
                j,
                learning_rate,
                max_X_cols,
                n_cols,
                n_features,
                n_samples,
                prediction,
                predictions,
                residual,
                selected_count,
                selected_features,
                theta,
                theta_view,
                total,
                y,
            ] = transaction.move()
        for idx in transaction.iterate(range(k)):  # type: int
            log(idx, k)
            prediction.fill(0.0)
            if selected_count != 0:
                selected_features = S[:selected_count]
                X_data = features[:, selected_features]
                if X_data.ndim == 1:
                    X_data = X_data.reshape(-1, 1)
                X_mean = np.mean(X_data, axis=0)
                X_std = np.std(X_data, axis=0)
                X_std = np.where(X_std == 0, 1, X_std)
                X_standardized = (X_data - X_mean) / X_std
                n_cols = X_standardized.shape[1] + 1
                X_allocated[:, 0] = 1.0
                X_allocated[:, 1:n_cols] = X_standardized
                X = X_allocated[:, :n_cols]
                y = target.flatten()
                theta[:n_cols] = 0.0
                theta_view = theta[:n_cols]
                learning_rate = 0.1 / len(y)
                for _ in range(10000):
                    predictions = np.dot(X, theta_view)
                    error = predictions - y
                    gradient = np.dot(X.T, error)
                    theta_view -= learning_rate * gradient
                for j in range(n_samples):
                    total = 0.0
                    for i in range(n_cols):
                        total += get_float(X, [j, i]) * get_float(theta_view, i)
                    prediction[j, 0] = total
            residual = target - prediction
            grad = np.dot(features.T, residual).flatten()
            if selected_count > 0:
                available_mask[S[:selected_count]] = False
            available_indices = np.where(available_mask)[0]
            if len(available_indices) == 0:
                break
            available_grad_values = grad[available_indices]
            best_relative_idx = np.argmax(available_grad_values)
            best_feature_idx = available_indices[best_relative_idx]
            best_grad_value = available_grad_values[best_relative_idx]
            if best_grad_value >= 0:
                S[selected_count] = best_feature_idx
                available_mask[best_feature_idx] = False
                selected_count += 1
            else:
                break
            transaction.commit(
                S,
                X,
                X_allocated,
                X_data,
                X_mean,
                X_standardized,
                X_std,
                _,
                available_grad_values,
                available_indices,
                available_mask,
                best_feature_idx,
                best_grad_value,
                best_relative_idx,
                error,
                grad,
                gradient,
                i,
                idx,
                j,
                learning_rate,
                max_X_cols,
                n_cols,
                n_features,
                n_samples,
                prediction,
                predictions,
                residual,
                selected_count,
                selected_features,
                theta,
                theta_view,
                total,
                y,
            )
    return S[:selected_count]


def main(dataset: str, k: int) -> None:
    features = np.load(f"experiment/omp/{dataset}_features.npy")
    target = np.load(f"experiment/omp/{dataset}_target.npy")
    S = run(features, target, k)
    print(S)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "dataset",
        choices=["dataset_20KB", "dataset_large", "healthstudy"],
        help="dataset to use",
    )
    parser.add_argument(
        "--k", type=int, default=100000, help="number of features to select"
    )
    args = parser.parse_args()
    main(args.dataset, args.k)
