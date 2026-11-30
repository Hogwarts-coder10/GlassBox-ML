import time
import numpy as np

from glassboxml.models import PCA
from glassboxml.models import SparseRandomProjection
from glassboxml.models import RandomForestClassifier


def generate_structured_data(n_samples=1000, n_features=600, n_informative=40, seed=42):
    """Generates high-dimensional data with genuine low-rank covariance structure."""
    rng = np.random.default_rng(seed)

    # 1. Generate latent informative signals
    Z_class_0 = rng.normal(-0.8, 1.0, (n_samples // 2, n_informative))
    Z_class_1 = rng.normal(0.8, 1.0, (n_samples // 2, n_informative))
    Z = np.vstack((Z_class_0, Z_class_1))
    y = np.hstack((np.zeros(n_samples // 2), np.ones(n_samples // 2)))

    # 2. Project latent signal into 600D space via random mixing matrix + background noise
    W = rng.normal(0, 1.0 / np.sqrt(n_informative), (n_informative, n_features))
    noise = rng.normal(0, 0.8, (n_samples, n_features))
    X = Z @ W + noise

    # 3. Shuffle
    indices = np.arange(n_samples)
    rng.shuffle(indices)
    return X[indices], y[indices]


def main():
    print("==================================================")
    print("   GlassBox-ML Benchmark: PCA vs. JL Projection   ")
    print("==================================================\n")

    n_samples = 1000
    n_features = 600
    n_components = 150  # Realistic target dimension for n=1000 under JL bounds

    print(f"Generating structured dataset: {n_samples} samples, {n_features} features...")
    X, y = generate_structured_data(n_samples=n_samples, n_features=n_features, seed=42)

    # 80/20 Train-Test Split
    split = int(0.8 * n_samples)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    print(f"Target dimension reduction: {n_features} -> {n_components}\n")

    # --- 1. The PCA Pipeline ---
    print("--- Pipeline A: PCA + Random Forest ---")
    pca = PCA(n_components=n_components)
    # Pass random_state=42 if your custom RandomForestClassifier supports it
    rf_pca = RandomForestClassifier(n_trees=20, max_depth=6)

    if not hasattr(pca, "transform"):
        raise AttributeError("Your PCA class must implement a separate .transform(X) method.")

    t0 = time.perf_counter()
    X_train_pca = pca.fit_transform(X_train)
    rf_pca.fit(X_train_pca, y_train)
    train_time_pca = time.perf_counter() - t0

    t0 = time.perf_counter()
    X_test_pca = pca.transform(X_test)
    preds_pca = rf_pca.predict(X_test_pca)
    infer_time_pca = time.perf_counter() - t0

    acc_pca = np.mean(preds_pca == y_test)
    print(f"-> Accuracy:       {acc_pca * 100:.2f}%")
    print(f"-> Train Time:     {train_time_pca:.4f}s")
    print(f"-> Inference Time: {infer_time_pca:.4f}s\n")

    # --- 2. The SRP Pipeline ---
    print("--- Pipeline B: Sparse Random Projection + Random Forest ---")
    srp = SparseRandomProjection(n_components=n_components, density="auto", random_state=42)
    rf_srp = RandomForestClassifier(n_trees=20, max_depth=6)

    t0 = time.perf_counter()
    X_train_srp = srp.fit_transform(X_train)
    rf_srp.fit(X_train_srp, y_train)
    train_time_srp = time.perf_counter() - t0

    t0 = time.perf_counter()
    X_test_srp = srp.transform(X_test)
    preds_srp = rf_srp.predict(X_test_srp)
    infer_time_srp = time.perf_counter() - t0

    acc_srp = np.mean(preds_srp == y_test)
    print(f"-> Accuracy:       {acc_srp * 100:.2f}%")
    print(f"-> Train Time:     {train_time_srp:.4f}s")
    print(f"-> Inference Time: {infer_time_srp:.4f}s\n")

    # --- 3. Honest Verdict ---
    print("==================================================")
    print("                 BENCHMARK RESULTS                ")
    print("==================================================")
    acc_gap = (acc_pca - acc_srp) * 100
    speedup = train_time_pca / (train_time_srp + 1e-9)

    if acc_gap > 0:
        print(f"Accuracy: PCA beat SRP by {acc_gap:.2f}%")
    else:
        print(f"Accuracy: SRP beat PCA by {abs(acc_gap):.2f}%")

    if speedup > 1.0:
        print(f"Speed:    SRP training was {speedup:.2f}x faster than PCA")
    else:
        print(f"Speed:    PCA training was {1/speedup:.2f}x faster than SRP")
    print("==================================================")


if __name__ == "__main__":
    main()
