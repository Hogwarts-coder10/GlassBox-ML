import time
import tracemalloc
import warnings
import numpy as np
from sklearn.datasets import load_breast_cancer, load_diabetes, load_wine
from sklearn.linear_model import LinearRegression as SkLinearRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier as SkKNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC as SkSVC
from sklearn.tree import DecisionTreeClassifier as SkDecisionTreeClassifier

# GlassBoxML imports
from glassboxml.models import (
    DecisionTreeClassifier,
    KNNClassifier,
    LinearRegression,
    SVM,
)

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# 1. Controlled Fault-Injection Benchmark (Precision / Recall / F1)
# ---------------------------------------------------------------------------
def _has_keyword(failure_modes: list[str], keywords: tuple[str, ...]) -> bool:
    joined = " ".join(failure_modes).lower()
    return any(kw.lower() in joined for kw in keywords)


def run_fault_injection_benchmark(n_seeds: int = 10) -> list[dict]:
    """
    Evaluates model.diagnose() across 4 controlled pathology regimes on real UCI
    datasets (Breast Cancer, Wine, Diabetes) with clean controls vs. injected faults.
    """
    cancer = load_breast_cancer()
    wine = load_wine()
    diabetes = load_diabetes()

    results = []

    # --- Scenario A: DecisionTree Overfitting (Depth-6 / Unpruned on Noisy Labels) ---
    tp = fp = fn = tn = 0
    for seed in range(n_seeds):
        rng = np.random.default_rng(seed)
        X_tr, _, y_tr, _ = train_test_split(
            wine.data, wine.target, train_size=120, stratify=wine.target, random_state=seed
        )

        # Clean control: shallow regularized tree on clean labels
        clean_tree = DecisionTreeClassifier(max_depth=3, min_samples_split=10)
        clean_tree.fit(X_tr, y_tr)
        clean_flagged = _has_keyword(
            clean_tree.failure_modes, ("fragmentation", "collapse")
        )
        if clean_flagged:
            fp += 1
        else:
            tn += 1

        # Faulty regime: depth=6 tree on 15% label-noise corrupted training data
        y_noisy = y_tr.copy()
        flip_idx = rng.choice(len(y_noisy), size=int(0.15 * len(y_noisy)), replace=False)
        y_noisy[flip_idx] = (y_noisy[flip_idx] + 1) % len(np.unique(y_tr))

        overfit_tree = DecisionTreeClassifier(max_depth=6, min_samples_split=2)
        overfit_tree.fit(X_tr, y_noisy)
        fault_flagged = _has_keyword(
            overfit_tree.failure_modes, ("fragmentation", "collapse")
        )
        if fault_flagged:
            tp += 1
        else:
            fn += 1

    results.append(_summarize_prf("DecisionTree Leaf Fragmentation (depth=6)", tp, fp, fn, tn))

    # --- Scenario B: k-NN Empirical Distance Concentration (Curse of Dimensionality) ---
    tp = fp = fn = tn = 0
    for seed in range(n_seeds):
        rng = np.random.default_rng(seed)
        X_base = StandardScaler().fit_transform(wine.data[:, :5])  # compact 5D informative core
        y_base = wine.target

        # Clean control: low-dimensional informative features (d=5)
        knn_clean = KNNClassifier(k=5)
        knn_clean.fit(X_base, y_base)
        if _has_keyword(knn_clean.failure_modes, ("curse of dimensionality", "concentrating")):
            fp += 1
        else:
            tn += 1

        # Faulty regime: append 9 isotropic Gaussian noise dimensions (total d=14 < static 15)
        noise_dims = rng.normal(0, 1.5, size=(X_base.shape[0], 9))
        X_high_d = np.hstack([X_base, noise_dims])
        knn_fault = KNNClassifier(k=5)
        knn_fault.fit(X_high_d, y_base)
        if _has_keyword(knn_fault.failure_modes, ("curse of dimensionality", "concentrating")):
            tp += 1
        else:
            fn += 1

    results.append(_summarize_prf("k-NN Distance Concentration (d=14 noise)", tp, fp, fn, tn))

    # --- Scenario C: Linear SVM Feature-Scale Oscillation ---
    tp = fp = fn = tn = 0
    y_bin = (cancer.target == 0).astype(int)
    for seed in range(n_seeds):
        X_tr, _, y_tr, _ = train_test_split(
            cancer.data[:, :8], y_bin, train_size=150, stratify=y_bin, random_state=seed
        )
        X_scaled = StandardScaler().fit_transform(X_tr)

        # Clean control: standardized features
        svm_clean = SVM(learning_rate=0.002, lambda_param=0.01, n_iters=120)
        svm_clean.fit(X_scaled, y_tr)
        if _has_keyword(svm_clean.failure_modes, ("unscaled", "oscillation", "instability")):
            fp += 1
        else:
            tn += 1

        # Faulty regime: inject 500x scale skew on feature 0
        X_skewed = X_scaled.copy()
        X_skewed[:, 0] *= 500.0
        svm_fault = SVM(learning_rate=0.002, lambda_param=0.01, n_iters=120)
        svm_fault.fit(X_skewed, y_tr)
        if _has_keyword(svm_fault.failure_modes, ("unscaled", "oscillation", "instability")):
            tp += 1
        else:
            fn += 1

    results.append(_summarize_prf("Linear SVM Scale Oscillation (500x skew)", tp, fp, fn, tn))

    # --- Scenario D: LinearRegression Multicollinearity (Diabetes + Collinear Clone) ---
    tp = fp = fn = tn = 0
    for seed in range(n_seeds):
        rng = np.random.default_rng(seed)
        X_tr, _, y_tr, _ = train_test_split(
            diabetes.data[:, :5], diabetes.target, train_size=150, random_state=seed
        )
        X_tr = StandardScaler().fit_transform(X_tr)

       # Clean control: orthogonalized/well-conditioned subset
        lr_clean = LinearRegression(epochs=200)
        lr_clean.fit(X_tr, y_tr)
        if _has_keyword(lr_clean.failure_modes, ("collinear", "multicollinearity", "condition")):
            fp += 1
        else:
            tn += 1

        # Faulty regime: append near-exact collinear duplicate (r > 0.999)
        collinear_col = X_tr[:, [0]] + rng.normal(0, 1e-3, size=(X_tr.shape[0], 1))
        X_col = np.hstack([X_tr, collinear_col])
        lr_fault = LinearRegression(epochs=200)
        lr_fault.fit(X_col, y_tr)
        if _has_keyword(lr_fault.failure_modes, ("collinear", "multicollinearity", "condition")):
            tp += 1
        else:
            fn += 1

    results.append(_summarize_prf("LinearRegression Collinearity (r > 0.999)", tp, fp, fn, tn))
    return results


def _summarize_prf(name: str, tp: int, fp: int, fn: int, tn: int) -> dict:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return {
        "Pathology": name,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "Precision": round(precision, 3),
        "Recall": round(recall, 3),
        "F1": round(f1, 3),
    }


# ---------------------------------------------------------------------------
# 2. Wall-Clock & Peak Memory Overhead Profiler vs. Scikit-Learn
# ---------------------------------------------------------------------------
def _measure_fit_and_diagnose(fn):
    tracemalloc.start()
    t0 = time.perf_counter()
    fn()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return elapsed_ms, peak_bytes / 1024.0  # ms, KiB


def run_overhead_profiler(sample_sizes=(200, 1000, 5000)) -> list[dict]:
    """
    Measures GlassBoxML (fit + diagnose) vs. Scikit-Learn (fit) across sample sizes.
    """
    rng = np.random.default_rng(42)
    rows = []

    for n in sample_sizes:
        X = rng.normal(size=(n, 10))
        y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)

        # DecisionTree comparison
        gb_ms, gb_kb = _measure_fit_and_diagnose(
            lambda: DecisionTreeClassifier(max_depth=5).fit(X, y).diagnose()
        )
        sk_ms, sk_kb = _measure_fit_and_diagnose(
            lambda: SkDecisionTreeClassifier(max_depth=5).fit(X, y)
        )
        rows.append(
            {
                "Model": "DecisionTree (depth=5)",
                "n_samples": n,
                "GlassBox_ms": round(gb_ms, 2),
                "Sklearn_ms": round(sk_ms, 2),
                "GlassBox_Peak_KiB": round(gb_kb, 1),
                "Sklearn_Peak_KiB": round(sk_kb, 1),
            }
        )

        # k-NN comparison
        gb_ms, gb_kb = _measure_fit_and_diagnose(
            lambda: KNNClassifier(k=5).fit(X, y).diagnose()
        )
        sk_ms, sk_kb = _measure_fit_and_diagnose(
            lambda: SkKNeighborsClassifier(n_neighbors=5).fit(X, y)
        )
        rows.append(
            {
                "Model": "KNNClassifier (k=5)",
                "n_samples": n,
                "GlassBox_ms": round(gb_ms, 2),
                "Sklearn_ms": round(sk_ms, 2),
                "GlassBox_Peak_KiB": round(gb_kb, 1),
                "Sklearn_Peak_KiB": round(sk_kb, 1),
            }
        )

    return rows


if __name__ == "__main__":
    print("=== 1. Controlled Fault-Injection Benchmark (UCI Datasets, 10 Seeds) ===")
    for row in run_fault_injection_benchmark(n_seeds=10):
        print(row)

    print("\n=== 2. GlassBoxML Instrumentation Overhead vs. Scikit-Learn ===")
    for row in run_overhead_profiler(sample_sizes=(200, 1000, 5000)):
        print(row)
