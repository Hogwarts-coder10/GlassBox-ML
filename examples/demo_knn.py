import numpy as np

from glassboxml.models import KNNClassifier
from glassboxml.preprocessing import StandardScaler

print("=================================================================")
print("        GLASSBOX ML: K-NEAREST NEIGHBORS DIAGNOSTICS             ")
print("=================================================================\n")

# --- 1. THE FEATURE SCALING TRAP ---
print("--- 1. UNSCALED DATA TRAP (Minkowski Distance Skew) ---")
# Feature 0: Age (20 to 60), Feature 1: Salary (30,000 to 120,000)
X_raw = np.array(
    [
        [22, 32000],
        [25, 35000],
        [24, 31000],  # Class 0: Young, Entry-level
        [55, 110000],
        [60, 120000],
        [58, 115000],  # Class 1: Senior, Executive
    ]
)
y = np.array([0, 0, 0, 1, 1, 1])

knn_unscaled = KNNClassifier(k=3, p=2)
knn_unscaled.fit(X_raw, y)

print("[Diagnostic Report - Unscaled]:")
for key, val in knn_unscaled.diagnose().items():
    print(f"  {key}: {val}")

# --- 2. PROPER SCALING & EVEN-K PARITY CHECK ---
print("\n--- 2. SCALED DATA + EVEN-K PARITY WARNING ---")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)

knn_even = KNNClassifier(k=4, p=1)  # Even k + Manhattan distance
knn_even.fit(X_scaled, y)

print(knn_even.explain())
print("\n[Diagnostic Report - Scaled & Even k]:")
for key, val in knn_even.diagnose().items():
    print(f"  {key}: {val}")

# --- 3. EMPIRICAL CURSE OF DIMENSIONALITY (d=14) ---
print("\n--- 3. EMPIRICAL DISTANCE CONCENTRATION AT d=14 ---")
rng = np.random.default_rng(7)
X_high_d = np.hstack([X_scaled, rng.normal(0, 1.5, size=(len(X_scaled), 12))])
knn_high_d = KNNClassifier(k=3, p=2)
knn_high_d.fit(X_high_d, y)
print("Distance Concentration:", knn_high_d.diagnose()["Distance Concentration"])
print("Failure Modes:", knn_high_d.failure_modes)
