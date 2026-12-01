import numpy as np

from glassboxml.models import SVM, SupportVectorRegressor
from glassboxml.preprocessing import StandardScaler

print("=================================================================")
print("        GLASSBOX ML: SUPPORT VECTOR MACHINES DIAGNOSTICS         ")
print("=================================================================\n")

# --- 1. CLASSIFICATION: UNSCALED DATA TRAP & CAUSAL TELEMETRY ---
print("--- 1. UNSCALED DATA TRAP & OPTIMIZATION TELEMETRY ---")
X_raw = np.array(
    [
        [1.0, 1000.0],
        [1.5, 1200.0],
        [1.2, 1100.0],  # Class 0
        [5.0, 5000.0],
        [5.5, 5200.0],
        [5.2, 5100.0],  # Class 1
    ]
)
y = np.array([0, 0, 0, 1, 1, 1])

svm_unscaled = SVM(learning_rate=0.01, lambda_param=0.01, n_iters=500)
svm_unscaled.fit(X_raw, y)
print("Failure Modes:", svm_unscaled.failure_modes)
print("Optimization Telemetry:", svm_unscaled.diagnose()["Optimization Telemetry"])

# --- 2. CLASSIFICATION: SCALED & MAXIMIZED MARGIN ---
print("\n--- 2. SCALED DATA: FINDING THE WIDEST STREET ---")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)

svm_clean = SVM(learning_rate=0.01, lambda_param=0.01, n_iters=500)
svm_clean.fit(X_scaled, y)

print(svm_clean.explain())
print("\n[Diagnostic Report - Scaled]:")
for key, val in svm_clean.diagnose().items():
    print(f"  {key}: {val}")

# --- 3. REGRESSION: THE EPSILON TUBE ---
print("\n--- 3. SUPPORT VECTOR REGRESSION (THE EPSILON TUBE) ---")
X_line = np.linspace(1, 5, 10).reshape(-1, 1)
y_line = 3.0 * X_line.flatten() + 2.0 + np.array([0.05, -0.05, 0.0, 0.8, -0.02, 0.01, -0.9, 0.04, -0.01, 0.0])

svr = SupportVectorRegressor(learning_rate=0.01, epsilon=0.5, n_iters=500)
svr.fit(X_line, y_line)

print(svr.explain())
print("SVR Optimization Telemetry:", svr.diagnose()["Optimization Telemetry"])
print(f"Predicted values for [2.0, 4.0]: {svr.predict(np.array([[2.0], [4.0]]))}")
