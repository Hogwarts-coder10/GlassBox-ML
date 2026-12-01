import numpy as np

from glassboxml.core._base_model import GlassBoxModel


class _SVMOptimizationDiagnosticsMixin:
    """
    Shared causal optimization telemetry & generalization diagnostics for
    Linear SVM and SupportVectorRegressor.
    """

    def _finalize_optimization_diagnostics(
        self,
        variance_ratio,
        sign_flips,
        loss_spikes,
        n_active_vectors,
        n_samples,
        active_label="support vectors",
    ):
        flip_rate = float(sign_flips / max(1, self.n_iters - 1))
        tail = self.loss_history[-20:] if len(self.loss_history) >= 5 else self.loss_history
        loss_volatility = (
            float(np.std(tail) / (np.mean(tail) + 1e-9)) if len(tail) >= 2 else 0.0
        )

        # High boundary/tube saturation check
        if n_active_vectors > (0.8 * n_samples):
            self.failure_modes.append(
                f"High boundary saturation ({n_active_vectors}/{n_samples} {active_label}). "
                "Data has heavy noise or non-linear structure; linear margin may underfit."
            )

        # Causal root-cause attribution linking pre-fit variance skew to post-fit oscillation
        root_cause = "Nominal convergence"
        if (
            loss_volatility > 0.25
            or flip_rate > 0.35
            or loss_spikes > (0.1 * self.n_iters)
        ):
            if variance_ratio > 10:
                root_cause = (
                    f"Step-size oscillation driven by unscaled feature variance "
                    f"({variance_ratio:.1f}x ratio) under lr={self.lr}"
                )
            else:
                root_cause = (
                    f"Subgradient step-size oscillation (lr={self.lr} too large for "
                    "non-smooth margin hinge corner)"
                )
            self.failure_modes.append(
                f"Optimization instability detected (loss_volatility={loss_volatility:.2f}, "
                f"gradient_flip_rate={flip_rate:.2f}). Root cause: {root_cause}."
            )

        self.optimization_telemetry_ = {
            "initial_loss": round(float(self.loss_history[0]), 4)
            if self.loss_history
            else None,
            "final_loss": round(float(self.loss_history[-1]), 4)
            if self.loss_history
            else None,
            "gradient_flip_rate": round(flip_rate, 4),
            "loss_spike_epochs": int(loss_spikes),
            "tail_loss_volatility": round(loss_volatility, 4),
            "active_boundary_points": int(n_active_vectors),
            "root_cause": root_cause,
        }

    def diagnose(self):
        report = super().diagnose()
        if hasattr(self, "optimization_telemetry_") and self.optimization_telemetry_:
            report["Optimization Telemetry"] = self.optimization_telemetry_
        return report


class SVM(_SVMOptimizationDiagnosticsMixin, GlassBoxModel):
    """
    Transparent Support Vector Machine (Linear).
    Uses Gradient Descent to minimize Hinge Loss and maximize the margin,
    with causal optimization telemetry linking feature scale skew to step instability.
    """

    def __init__(self, learning_rate=0.001, lambda_param=0.01, n_iters=1000):
        super().__init__()
        self.lr = learning_rate
        self.lambda_param = lambda_param
        self.n_iters = n_iters
        self.w = None
        self.b = None
        self.classes_ = None
        self.support_vectors_ = None
        self.n_support_vectors_ = 0
        self.optimization_telemetry_ = {}

    def check_assumptions(self, X, y):
        self.failure_modes = []
        n_samples, n_features = X.shape

        variances = np.var(X, axis=0)
        variance_ratio = float(np.max(variances) / (np.min(variances) + 1e-9))
        if variance_ratio > 10:
            self.failure_modes.append(
                f"[WARNING] SVMs are highly sensitive to unscaled data (variance ratio={variance_ratio:.1f}x)! "
                "The margin will be skewed by the largest-variance feature and step updates will oscillate. "
                "Always use StandardScaler before fitting an SVM."
            )

        if n_samples < n_features:
            self.failure_modes.append(
                "High-dimensional regime (n_samples < n_features). Data is trivially linearly separable; "
                "consider stronger regularization (higher lambda_param) to prevent margin overfitting."
            )
        return self.failure_modes

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self._store_dataset_stats(X)
        self.check_assumptions(X, y)

        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError(
                "GlassBox Error: This basic SVM only supports binary classification (2 classes)."
            )

        # Safe mapping for any binary labels (e.g. {0, 1}, {-1, 1}, {1, 2})
        y_ = np.where(y == self.classes_[0], -1, 1)

        n_samples, n_features = X.shape
        variances = np.var(X, axis=0)
        variance_ratio = float(np.max(variances) / (np.min(variances) + 1e-9))

        self.w = np.zeros(n_features)
        self.b = 0.0

        print(
            f"Training SVM (Iterating {self.n_iters} times to find the widest street)..."
        )

        sign_flips = 0
        loss_spikes = 0
        prev_dw = None
        prev_loss = None

        for _ in range(self.n_iters):
            for idx, x_i in enumerate(X):
                condition = y_[idx] * (np.dot(x_i, self.w) - self.b) >= 1
                if condition:
                    dw = 2 * self.lambda_param * self.w
                    db = 0
                else:
                    dw = 2 * self.lambda_param * self.w - np.dot(x_i, y_[idx])
                    db = y_[idx]

                self.w -= self.lr * dw
                self.b -= self.lr * db

            margins = y_ * (np.dot(X, self.w) - self.b)
            hinge = np.maximum(0, 1 - margins)
            epoch_loss = float(self.lambda_param * np.dot(self.w, self.w) + np.mean(hinge))

            violated = margins < 1
            epoch_dw = (
                2 * self.lambda_param * self.w
                - np.dot(X[violated].T, y_[violated]) / n_samples
            )
            epoch_db = float(np.sum(y_[violated]) / n_samples)

            if prev_dw is not None:
                cos_sim = np.dot(epoch_dw, prev_dw) / (
                    np.linalg.norm(epoch_dw) * np.linalg.norm(prev_dw) + 1e-12
                )
                if cos_sim < 0:
                    sign_flips += 1
            prev_dw = epoch_dw.copy()

            if prev_loss is not None and epoch_loss > prev_loss * 1.25:
                loss_spikes += 1
            prev_loss = epoch_loss

            self._record_step(
                epoch_loss=epoch_loss,
                epoch_gradients={"dw": epoch_dw.copy(), "db": epoch_db},
            )

        # Post-fit Support Vector inspection
        final_margins = y_ * (np.dot(X, self.w) - self.b)
        sv_mask = final_margins <= 1.001
        self.support_vectors_ = X[sv_mask]
        self.n_support_vectors_ = int(np.sum(sv_mask))

        self._finalize_optimization_diagnostics(
            variance_ratio=variance_ratio,
            sign_flips=sign_flips,
            loss_spikes=loss_spikes,
            n_active_vectors=self.n_support_vectors_,
            n_samples=n_samples,
            active_label="support vectors",
        )

        self.is_fitted = True
        self.training_error = round(float(self.loss_history[-1]), 4)
        return self

    def predict(self, X):
        if not self.is_fitted:
            raise ValueError(
                "GlassBox Error: Model is not fitted yet. Call .fit() first."
            )
        X = np.asarray(X, dtype=float)
        approx = np.dot(X, self.w) - self.b
        predicted_labels = np.sign(approx)
        predicted_labels = np.where(predicted_labels == 0, 1, predicted_labels)
        return np.where(predicted_labels == -1, self.classes_[0], self.classes_[1])

    def explain(self):
        if not self.is_fitted:
            return "Model is not fitted."

        norm_w = np.linalg.norm(self.w)
        margin_width = 2.0 / (norm_w + 1e-9)
        status = self.optimization_telemetry_.get("root_cause", "N/A")

        explanation = (
            "--- GlassBox Explanation: Linear SVM ---\n"
            f"Weights (Normal Vector to Hyperplane): {self.w}\n"
            f"Bias (Offset from Origin): {self.b:.4f}\n"
            f"Geometric Margin Width (2 / ||w||): {margin_width:.4f}\n"
            f"Active Support Vectors: {self.n_support_vectors_}\n"
            f"Optimization Status: {status}\n\n"
            "Interpretation: The SVM drew a rigid hyperplane through the data space, "
            "optimizing weights to separate classes while maximizing street width."
        )
        return explanation


class SupportVectorRegressor(_SVMOptimizationDiagnosticsMixin, GlassBoxModel):
    """
    Transparent Support Vector Regressor (Linear SVR).
    Uses Gradient Descent to fit an Epsilon-Tube over continuous data,
    recording full epoch trajectory and tube-boundary diagnostics.
    """

    def __init__(
        self, learning_rate=0.01, lambda_param=0.01, epsilon=0.1, n_iters=1000
    ):
        super().__init__()
        self.lr = learning_rate
        self.lambda_param = lambda_param
        self.epsilon = epsilon
        self.n_iters = n_iters
        self.w = None
        self.b = None
        self.support_vectors_ = None
        self.n_support_vectors_ = 0
        self.optimization_telemetry_ = {}

    def check_assumptions(self, X, y):
        self.failure_modes = []
        variances = np.var(X, axis=0)
        variance_ratio = float(np.max(variances) / (np.min(variances) + 1e-9))
        if variance_ratio > 10:
            self.failure_modes.append(
                f"[WARNING] SVR geometry is highly sensitive to unscaled data (variance ratio={variance_ratio:.1f}x)! "
                "The epsilon tube will be distorted and gradient steps will oscillate. "
                "Always use StandardScaler first."
            )

        y_std = float(np.std(y))
        if y_std > 0 and self.epsilon > 0.5 * y_std:
            self.failure_modes.append(
                f"[WARNING] Epsilon tube width ({self.epsilon}) exceeds 50% of target std ({y_std:.3f}). "
                "Most points will fall inside the dead-zone, causing severe underfitting."
            )
        return self.failure_modes

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self._store_dataset_stats(X)
        self.check_assumptions(X, y)

        n_samples, n_features = X.shape
        variances = np.var(X, axis=0)
        variance_ratio = float(np.max(variances) / (np.min(variances) + 1e-9))

        self.w = np.zeros(n_features)
        self.b = 0.0

        print(
            f"Training SVR (Iterating {self.n_iters} times to fit the Epsilon-Tube)..."
        )

        sign_flips = 0
        loss_spikes = 0
        prev_dw = None
        prev_loss = None

        for _ in range(self.n_iters):
            for idx, x_i in enumerate(X):
                prediction = np.dot(x_i, self.w) + self.b
                error = y[idx] - prediction

                if error >= self.epsilon:
                    dw = 2 * self.lambda_param * self.w - x_i
                    db = -1
                elif error <= -self.epsilon:
                    dw = 2 * self.lambda_param * self.w + x_i
                    db = 1
                else:
                    dw = 2 * self.lambda_param * self.w
                    db = 0

                self.w -= self.lr * dw
                self.b -= self.lr * db

            # Record full-batch regularized epsilon-insensitive loss & gradient
            preds = np.dot(X, self.w) + self.b
            residuals = y - preds
            eps_loss = np.maximum(0.0, np.abs(residuals) - self.epsilon)
            epoch_loss = float(
                self.lambda_param * np.dot(self.w, self.w) + np.mean(eps_loss)
            )

            above = residuals >= self.epsilon
            below = residuals <= -self.epsilon
            epoch_dw = (
                2 * self.lambda_param * self.w
                - np.sum(X[above], axis=0) / n_samples
                + np.sum(X[below], axis=0) / n_samples
            )
            epoch_db = float((-np.sum(above) + np.sum(below)) / n_samples)

            if prev_dw is not None:
                cos_sim = np.dot(epoch_dw, prev_dw) / (
                    np.linalg.norm(epoch_dw) * np.linalg.norm(prev_dw) + 1e-12
                )
                if cos_sim < 0:
                    sign_flips += 1
            prev_dw = epoch_dw.copy()

            if prev_loss is not None and epoch_loss > prev_loss * 1.25:
                loss_spikes += 1
            prev_loss = epoch_loss

            self._record_step(
                epoch_loss=epoch_loss,
                epoch_gradients={"dw": epoch_dw.copy(), "db": epoch_db},
            )

        # Post-fit tube-boundary Support Vector inspection
        final_residuals = np.abs(y - (np.dot(X, self.w) + self.b))
        sv_mask = final_residuals >= (self.epsilon - 1e-6)
        self.support_vectors_ = X[sv_mask]
        self.n_support_vectors_ = int(np.sum(sv_mask))

        self._finalize_optimization_diagnostics(
            variance_ratio=variance_ratio,
            sign_flips=sign_flips,
            loss_spikes=loss_spikes,
            n_active_vectors=self.n_support_vectors_,
            n_samples=n_samples,
            active_label="points on/outside epsilon-tube",
        )

        self.is_fitted = True
        self.training_error = round(float(self.loss_history[-1]), 4)
        return self

    def predict(self, X):
        if not self.is_fitted:
            raise ValueError(
                "GlassBox Error: Model is not fitted yet. Call .fit() first."
            )
        X = np.asarray(X, dtype=float)
        return np.dot(X, self.w) + self.b

    def explain(self):
        if not self.is_fitted:
            return "Model is not fitted."

        status = self.optimization_telemetry_.get("root_cause", "N/A")
        explanation = (
            "--- GlassBox Explanation: Linear SVR ---\n"
            f"Weights (Slope of the Tube): {self.w}\n"
            f"Bias (Y-Intercept): {self.b:.4f}\n"
            f"Epsilon (Tube Width): ±{self.epsilon}\n"
            f"Active Tube Support Vectors: {self.n_support_vectors_}\n"
            f"Optimization Status: {status}\n\n"
            "Interpretation: The SVR drew a continuous straight 'tube' through the data. "
            "Points inside the ±epsilon tube incur zero penalty; only points on or outside "
            "the boundary exert gradient force on the slope."
        )
        return explanation
