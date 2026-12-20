import numpy as np

from glassboxml.core._base_model import GlassBoxModel


class _XGBNode:
    def __init__(
        self, feature=None, threshold=None, left=None, right=None, value=None, gain=0.0
    ):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value
        self.gain = gain

    def is_leaf(self):
        return self.value is not None


class _XGBTree:
    def __init__(self, max_depth=3, reg_lambda=1.0, gamma=0.0, min_child_weight=1.0):
        self.max_depth = max_depth
        self.reg_lambda = reg_lambda
        self.gamma = gamma
        self.min_child_weight = min_child_weight
        self.root = None
        self.split_gains = []
        self.n_leaves = 0

    def _leaf_weight(self, G, H):
        return -G / (H + self.reg_lambda)

    def _similarity_score(self, G, H):
        return (G ** 2) / (H + self.reg_lambda)

    def fit(self, X, grad, hess):
        self.split_gains = []
        self.n_leaves = 0
        self.root = self._build(X, grad, hess, depth=0)
        return self

    def _build(self, X, g, h, depth):
        G_total, H_total = np.sum(g), np.sum(h)

        if depth >= self.max_depth or X.shape[0] < 2:
            self.n_leaves += 1
            return _XGBNode(value=self._leaf_weight(G_total, H_total))

        parent_score = self._similarity_score(G_total, H_total)
        best_gain = self.gamma
        best_feat = None
        best_thresh = None
        best_left_mask = None

        for feat in range(X.shape[1]):
            col = X[:, feat]
            unique_vals = np.unique(col)
            if len(unique_vals) <= 1:
                continue
            thresholds = (unique_vals[:-1] + unique_vals[1:]) / 2.0
            for thresh in thresholds:
                left_mask = col <= thresh
                right_mask = ~left_mask
                H_left, H_right = np.sum(h[left_mask]), np.sum(h[right_mask])
                if H_left < self.min_child_weight or H_right < self.min_child_weight:
                    continue
                G_left, G_right = np.sum(g[left_mask]), np.sum(g[right_mask])
                gain = 0.5 * (
                    self._similarity_score(G_left, H_left)
                    + self._similarity_score(G_right, H_right)
                    - parent_score
                ) - self.gamma
                if gain > best_gain:
                    best_gain = gain
                    best_feat = feat
                    best_thresh = thresh
                    best_left_mask = left_mask

        if best_feat is None:
            self.n_leaves += 1
            return _XGBNode(value=self._leaf_weight(G_total, H_total))

        self.split_gains.append((best_feat, float(best_thresh), float(best_gain)))
        left_child = self._build(
            X[best_left_mask], g[best_left_mask], h[best_left_mask], depth + 1
        )
        right_child = self._build(
            X[~best_left_mask], g[~best_left_mask], h[~best_left_mask], depth + 1
        )
        return _XGBNode(
            feature=best_feat,
            threshold=best_thresh,
            left=left_child,
            right=right_child,
            gain=float(best_gain),
        )

    def _predict_one(self, x, node):
        if node.is_leaf():
            return node.value
        if x[node.feature] <= node.threshold:
            return self._predict_one(x, node.left)
        return self._predict_one(x, node.right)

    def predict(self, X):
        return np.array([self._predict_one(row, self.root) for row in X], dtype=np.float64)


class XGBoost(GlassBoxModel):
    """
    Educational second-order Gradient Boosted Trees (XGBoost formulation).

    Integrates with GlassBoxModel diagnostics:
        - loss_history: loss per boosting round
        - gradient_history: mean |gradient| and mean hessian per round
        - training_error: final round loss
        - _get_effective_params(): total leaf weights + base score
    """

    def __init__(
        self,
        n_estimators=50,
        learning_rate=0.1,
        max_depth=3,
        reg_lambda=1.0,
        gamma=0.0,
        min_child_weight=1.0,
        task="regression",
    ):
        super().__init__()
        if task not in ("regression", "classification"):
            raise ValueError("task must be 'regression' or 'classification'.")
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.reg_lambda = reg_lambda
        self.gamma = gamma
        self.min_child_weight = min_child_weight
        self.task = task

        self.base_score_ = 0.0
        self.trees_ = []
        self.feature_importances_ = None

    @staticmethod
    def _sigmoid(z):
        z = np.clip(z, -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(-z))

    def _grad_hess(self, y, raw_preds):
        if self.task == "regression":
            g = raw_preds - y
            h = np.ones_like(y, dtype=np.float64)
            loss = float(0.5 * np.mean((raw_preds - y) ** 2))
        else:
            p = self._sigmoid(raw_preds)
            g = p - y
            h = np.maximum(p * (1.0 - p), 1e-12)
            p_clip = np.clip(p, 1e-12, 1.0 - 1e-12)
            loss = float(-np.mean(y * np.log(p_clip) + (1.0 - y) * np.log(1.0 - p_clip)))
        return g, h, loss

    def _get_effective_params(self):
        # Total leaf weights across all trees + the initial base score
        return sum(tree.n_leaves for tree in self.trees_) + 1

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self._store_dataset_stats(X)

        self.trees_ = []
        self.loss_history = []
        self.gradient_history = []
        gain_totals = np.zeros(X.shape[1], dtype=np.float64)

        if self.task == "regression":
            self.base_score_ = float(np.mean(y))
        else:
            p0 = np.clip(np.mean(y), 1e-6, 1.0 - 1e-6)
            self.base_score_ = float(np.log(p0 / (1.0 - p0)))

        raw_preds = np.full(X.shape[0], self.base_score_, dtype=np.float64)

        for _ in range(self.n_estimators):
            g, h, loss = self._grad_hess(y, raw_preds)
            self._record_step(
                loss,
                {
                    "mean_abs_grad": float(np.mean(np.abs(g))),
                    "mean_hess": float(np.mean(h)),
                },
            )

            tree = _XGBTree(
                max_depth=self.max_depth,
                reg_lambda=self.reg_lambda,
                gamma=self.gamma,
                min_child_weight=self.min_child_weight,
            )
            tree.fit(X, g, h)
            raw_preds += self.learning_rate * tree.predict(X)
            self.trees_.append(tree)

            for feat, _, gain in tree.split_gains:
                gain_totals[feat] += gain

        total_gain = np.sum(gain_totals)
        self.feature_importances_ = (
            gain_totals / total_gain if total_gain > 0 else gain_totals
        )
        self.training_error = self.loss_history[-1] if self.loss_history else None
        self.is_fitted = True
        return self

    def decision_function(self, X):
        if not self.is_fitted:
            raise ValueError(
                "GlassBox Error: Model is not fitted yet. Call .fit() first."
            )
        X = np.asarray(X, dtype=np.float64)
        raw_preds = np.full(X.shape[0], self.base_score_, dtype=np.float64)
        for tree in self.trees_:
            raw_preds += self.learning_rate * tree.predict(X)
        return raw_preds

    def predict_proba(self, X):
        if self.task != "classification":
            raise ValueError(
                "predict_proba is only available for task='classification'."
            )
        p1 = self._sigmoid(self.decision_function(X))
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X):
        raw = self.decision_function(X)
        if self.task == "regression":
            return raw
        return (self._sigmoid(raw) >= 0.5).astype(int)

    def explain(self):
        if not self.is_fitted:
            return "XGBoost is not fitted yet."
        return (
            "--- GlassBox Explanation: XGBoost ---\n"
            f"Task: {self.task}\n"
            f"Trees Built: {len(self.trees_)} | Learning Rate: {self.learning_rate}\n"
            f"Regularization: lambda={self.reg_lambda}, gamma={self.gamma}\n"
            f"Base Score: {self.base_score_:.4f}\n"
            f"Initial Loss: {self.loss_history[0]:.4f} -> Final Loss: {self.loss_history[-1]:.4f}\n"
            f"Effective Parameters (Leaves + Base): {self._get_effective_params()}\n"
            f"Gain-Based Feature Importances: {np.round(self.feature_importances_, 4).tolist()}"
        )

