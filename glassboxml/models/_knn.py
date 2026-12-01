import numpy as np

from glassboxml.core._base_model import GlassBoxModel


class KNNClassifier(GlassBoxModel):
    """
    Transparent K-Nearest Neighbors Classifier.
    A non-parametric, lazy learning algorithm based purely on Minkowski geometric distance,
    exposing empirical distance concentration (curse of dimensionality) diagnostics.
    """

    def __init__(self, k=3, p=2):
        super().__init__()
        if p <= 0:
            raise ValueError("p must be strictly positive (p > 0) for Minkowski distance.")
        self.loss_history = None
        self.k = k
        self.p = p  # 1: Manhattan, 2: Euclidean, >0: General Minkowski
        self.X_train = None
        self.y_train = None
        self.distance_diagnostics_ = {}

    def _metric_label(self):
        if self.p == 1:
            return "Manhattan (p=1)"
        if self.p == 2:
            return "Euclidean (p=2)"
        return f"Minkowski (p={self.p})"

    def _pairwise_distances(self, A, B):
        """Vectorized pairwise Minkowski distance matrix between rows of A and rows of B."""
        if self.p == 2:
            sq_a = np.sum(A**2, axis=1, keepdims=True)
            sq_b = np.sum(B**2, axis=1, keepdims=True).T
            dist_sq = np.maximum(sq_a + sq_b - 2.0 * (A @ B.T), 0.0)
            return np.sqrt(dist_sq)
        if self.p == 1:
            return np.sum(np.abs(A[:, None, :] - B[None, :, :]), axis=2)
        return np.sum(np.abs(A[:, None, :] - B[None, :, :]) ** self.p, axis=2) ** (
            1.0 / self.p
        )

    def _compute_distance_concentration(self, dist_matrix):
        """
        Measures empirical curse of dimensionality under the active Minkowski norm:
          1. Relative Contrast: R_c = E[(d_max - d_min) / d_min]
          2. Local Neighborhood Ratio: rho_local = E[d_min / d_median]
          3. Distance Coefficient of Variation: CV = E[std(d) / mean(d)]
        """
        n = dist_matrix.shape[0]
        if n <= 2:
            return {}

        masked = dist_matrix.copy()
        np.fill_diagonal(masked, np.nan)

        d_min = np.nanmin(masked, axis=1)
        d_med = np.nanmedian(masked, axis=1)
        d_max = np.nanmax(masked, axis=1)
        d_mean = np.nanmean(masked, axis=1)
        d_std = np.nanstd(masked, axis=1)

        relative_contrast = float(np.mean((d_max - d_min) / (d_min + 1e-9)))
        local_neighbor_ratio = float(np.mean(d_min / (d_med + 1e-9)))
        distance_cv = float(np.mean(d_std / (d_mean + 1e-9)))

        return {
            "metric": self._metric_label(),
            "p": self.p,
            "relative_contrast": round(relative_contrast, 4),
            "local_neighbor_ratio": round(local_neighbor_ratio, 4),
            "distance_cv": round(distance_cv, 4),
        }

    def check_assumptions(self, X, y):
        self.failure_modes = []
        n_samples = X.shape[0]

        if self.k % 2 == 0:
            self.failure_modes.append(
                f"Parity Warning: k is set to an even number ({self.k}). In binary classification, "
                "this can lead to voting ties. Consider using an odd k."
            )

        if self.k >= n_samples:
            self.failure_modes.append(
                f"k ({self.k}) >= number of samples ({n_samples}). Model will just predict the majority class."
            )

        variance = np.var(X, axis=0)
        max_var, min_var = np.max(variance), np.min(variance)

        if min_var > 0 and (max_var / min_var) > 10:
            self.failure_modes.append(
                "Unscaled features detected. The feature with the massive variance "
                "will completely dominate the Minkowski distance calculation. Please use StandardScaler."
            )

        _, counts = np.unique(y, return_counts=True)
        if len(counts) > 1 and (np.max(counts) / np.min(counts)) > 4.0:
            self.failure_modes.append(
                "Class imbalance detected (>4:1 ratio). Majority class neighbors may overwhelm minority boundaries."
            )

        return self.failure_modes

    def _get_effective_params(self):
        """
        Overrides GlassBoxModel._get_effective_params():
        Effective degrees of freedom scale inversely with neighborhood size (~N / k).
        """
        n_samples = self.dataset_stats_.get("n_samples", 0)
        if n_samples > 0:
            return max(1, int(np.ceil(n_samples / max(self.k, 1))))
        return super()._get_effective_params()

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self._store_dataset_stats(X)
        self.check_assumptions(X, y)

        # Lazy Learning: Store training data into the memory bank
        self.X_train = X
        self.y_train = y
        self.is_fitted = True

        # Bounded diagnostic probe (caps O(N^2) memory at max 500x500)
        max_diag = min(len(X), 500)
        if len(X) > max_diag:
            diag_idx = np.linspace(0, len(X) - 1, max_diag, dtype=int)
            X_diag, y_diag = X[diag_idx], y[diag_idx]
        else:
            X_diag, y_diag = X, y

        dist_matrix = self._pairwise_distances(X_diag, X_diag)
        self.distance_diagnostics_ = self._compute_distance_concentration(dist_matrix)

        rc = self.distance_diagnostics_.get("relative_contrast", 1.0)
        local_ratio = self.distance_diagnostics_.get("local_neighbor_ratio", 0.0)
        cv = self.distance_diagnostics_.get("distance_cv", 1.0)
        n_features = X.shape[1]

        # Empirical Curse-of-Dimensionality check (replaces static n_features >= 15)
        if rc < 0.45 or local_ratio > 0.50 or cv < 0.20:
            self.failure_modes.append(
                f"Curse of Dimensionality detected empirically ({self._metric_label()}, d={n_features}, "
                f"local_neighbor_ratio={local_ratio:.3f}, distance_cv={cv:.3f}). "
                "Nearest neighbors are concentrating near median dataset distances, degrading locality."
            )

        # Leave-One-Out (LOO) error on diagnostic probe for generalization_estimate
        if len(X_diag) > self.k:
            loo_dists = dist_matrix.copy()
            np.fill_diagonal(loo_dists, np.inf)
            k_indices = np.argsort(loo_dists, axis=1)[:, : self.k]
            loo_preds = []
            for row_idx in k_indices:
                unique_labels, counts = np.unique(y_diag[row_idx], return_counts=True)
                loo_preds.append(unique_labels[np.argmax(counts)])
            self.training_error = round(float(np.mean(np.array(loo_preds) != y_diag)), 4)
        else:
            self.training_error = 0.0

        self.loss_history = ["N/A"]
        return self

    def _compute_distance(self, x1, x2):
        return np.sum(np.abs(x1 - x2) ** self.p) ** (1.0 / self.p)

    def predict(self, X):
        if not self.is_fitted:
            raise ValueError(
                "GlassBox Error: Model is not fitted yet. Call .fit() first."
            )

        X = np.asarray(X, dtype=float)
        y_pred = []
        for x_new in X:
            distances = [
                self._compute_distance(x_new, x_train) for x_train in self.X_train
            ]
            k_indices = np.argsort(distances)[: self.k]
            k_nearest_labels = [self.y_train[i] for i in k_indices]

            unique_labels, counts = np.unique(k_nearest_labels, return_counts=True)
            y_pred.append(unique_labels[np.argmax(counts)])

        return np.array(y_pred)

    def diagnose(self):
        report = super().diagnose()
        if self.distance_diagnostics_:
            report["Distance Concentration"] = self.distance_diagnostics_
        return report

    def explain(self):
        """Translates the lazy-learning configuration into human readable text."""
        if not self.is_fitted:
            return "Model is not fitted."

        metric = (
            "Manhattan (Grid-like)"
            if self.p == 1
            else "Euclidean (Straight-line)"
            if self.p == 2
            else f"Minkowski (p={self.p})"
        )
        samples = self.dataset_stats_.get("n_samples", 0)
        local_ratio = self.distance_diagnostics_.get("local_neighbor_ratio", "N/A")

        return (
            "--- GlassBox Explanation: K-Nearest Neighbors ---\n"
            f"Neighbors Polled (k): {self.k}\n"
            f"Distance Metric: {metric}\n"
            f"Memory Bank: {samples} samples actively stored.\n"
            f"Empirical Local Contrast (d_min / d_med): {local_ratio}\n"
            "Interpretation: KNN has no equation. It predicts by measuring the Minkowski distance between "
            "the new point and every point in its memory bank, taking a majority vote among the closest neighbors."
        )
