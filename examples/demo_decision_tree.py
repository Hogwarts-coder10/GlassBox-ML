import matplotlib
matplotlib.use("QtAgg")

import numpy as np

from glassboxml.models import DecisionTreeClassifier, DecisionTreeRegressor

print("=================================================================")
print("      GLASSBOX ML: DECISION TREE DIAGNOSTICS DEMO                ")
print("=================================================================\n")

# --- 1. CLASSIFICATION & SCALE INVARIANCE ---
print("--- 1. CLASSIFICATION: SCALE INVARIANCE CHECK ---")
# Feature 0 is small (1-3), Feature 1 is massive (10,000 - 50,000)
X_unscaled = np.array(
    [[1, 10000], [2, 12000], [1.5, 11000], [8, 45000], [9, 50000], [8.5, 48000]]
)
y_class = np.array([0, 0, 0, 1, 1, 1])

dt_clf = DecisionTreeClassifier(max_depth=3, criterion="gini")
dt_clf.fit(X_unscaled, y_class)

print(dt_clf.explain())
print("\n[Diagnostic Report]:")
for key, val in dt_clf.diagnose().items():
    print(f"  {key}: {val}")

# --- 2. POST-FIT LEAF FRAGMENTATION (SHALLOW-BUT-OVERFIT TREE) ---
print("\n--- 2. POST-FIT TOPOLOGY: DEPTH-6 OVERFITTING ON NOISY DATA ---")
rng = np.random.default_rng(42)
X_noisy = rng.normal(size=(120, 4))
y_noisy = (X_noisy[:, 0] + X_noisy[:, 1] > 0).astype(int)
flip_idx = rng.choice(120, size=18, replace=False)  # 15% label noise
y_noisy[flip_idx] = 1 - y_noisy[flip_idx]

deep_tree = DecisionTreeClassifier(max_depth=6, min_samples_split=2)
deep_tree.fit(X_noisy, y_noisy)
print("Detected Failure Modes:", deep_tree.failure_modes)
print("Tree Topology:", deep_tree.diagnose()["Tree Topology"])
print("Generalization Estimate:", deep_tree.generalization_estimate)

# --- 3. REGRESSION (VARIANCE REDUCTION) ---
print("\n--- 3. REGRESSION: STEP-FUNCTION APPROXIMATION ---")
X_reg = np.array([[1], [2], [3], [4], [5], [6], [7], [8]])
y_reg = np.array([10, 12, 11, 50, 52, 51, 90, 92])  # Distinct step jumps

dt_reg = DecisionTreeRegressor(max_depth=2, min_samples_split=2)
dt_reg.fit(X_reg, y_reg)

print(dt_reg.explain())
print(f"Predictions on [2.5, 5.5, 7.5]: {dt_reg.predict([[2.5], [5.5], [7.5]])}")
