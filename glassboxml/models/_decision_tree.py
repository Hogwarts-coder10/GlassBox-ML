import numpy as np

from glassboxml.core._base_model import GlassBoxModel


class Node:
    """A single decision node or leaf in the tree."""

    def __init__(
        self,
        feature=None,
        threshold=None,
        left=None,
        right=None,
        *,
        value=None,
        n_samples=0,
        impurity=0.0,
    ):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value
        self.n_samples = n_samples
        self.impurity = impurity

    def is_leaf_node(self):
        return self.value is not None


class _TreeDiagnosticsMixin:
    """
    Post-fit structural topology & generalization diagnostics shared across
    DecisionTreeClassifier and DecisionTreeRegressor.
    """

    def _inspect_tree_topology(self):
        if self.root is None:
            return {}

        leaves = []
        max_reached_depth = 0

        def _traverse(node, depth):
            nonlocal max_reached_depth
            if node is None:
                return
            max_reached_depth = max(max_reached_depth, depth)

            if node.is_leaf_node():
                leaves.append((node.n_samples, node.impurity, depth))
            else:
                _traverse(node.left, depth + 1)
                _traverse(node.right, depth + 1)

        _traverse(self.root, 0)

        n_samples = self.dataset_stats_.get("n_samples", 0)
        n_leaves = len(leaves)
        if n_leaves == 0 or n_samples == 0:
            return {}

        leaf_counts = np.array([c for c, _, _ in leaves], dtype=float)
        leaf_impurities = np.array([imp for _, imp, _ in leaves], dtype=float)

        singleton_leaves = int(np.sum(leaf_counts <= 2))
        singleton_leaf_ratio = float(singleton_leaves / n_leaves)
        leaf_to_sample_ratio = float(n_leaves / n_samples)
        median_leaf_support = float(np.median(leaf_counts))
        weighted_leaf_impurity = float(np.sum(leaf_counts * leaf_impurities) / n_samples)
        eff_depth_util = (
            float(max_reached_depth / self.max_depth)
            if (self.max_depth is not None and self.max_depth > 0)
            else 1.0
        )

        return {
            "n_leaves": n_leaves,
            "actual_depth": max_reached_depth,
            "effective_depth_utilization": round(eff_depth_util, 4),
            "leaf_to_sample_ratio": round(leaf_to_sample_ratio, 4),
            "singleton_leaf_ratio": round(singleton_leaf_ratio, 4),
            "median_leaf_support": median_leaf_support,
            "weighted_leaf_impurity": round(weighted_leaf_impurity, 4),
        }

    def _evaluate_post_fit_failure_modes(self):
        """
        Replaces static pre-fit `max_depth > 10` checks with empirical leaf-density
        and micro-leaf memorization diagnostics after tree construction.
        """
        topo = self.tree_topology_
        if not topo:
            return

        n_samples = self.dataset_stats_.get("n_samples", 0)
        n_leaves = topo["n_leaves"]
        actual_depth = topo["actual_depth"]
        leaf_ratio = topo["leaf_to_sample_ratio"]
        singleton_ratio = topo["singleton_leaf_ratio"]

        # 1. Leaf fragmentation relative to dataset size (catches shallow-but-overfit trees)
        if leaf_ratio >= 0.15 and n_leaves >= 6:
            self.failure_modes.append(
                f"High post-fit leaf fragmentation detected ({n_leaves} leaves for "
                f"{n_samples} samples, ratio={leaf_ratio:.2f} at actual_depth={actual_depth}). "
                "The tree is partitioning local noise even without extreme depth."
            )

        # 2. Leaf support collapse (leaves isolating 1-2 noisy points)
        if singleton_ratio >= 0.35 and n_leaves >= 6:
            self.failure_modes.append(
                f"Leaf support collapse detected ({singleton_ratio:.0%} of leaves contain "
                "<=2 samples). Consider increasing min_samples_split or pruning."
            )

    def _get_effective_params(self):
        """
        Overrides GlassBoxModel._get_effective_params():
        Each terminal leaf acts as a local constant estimator, inflated by
        singleton-leaf memorization fraction.
        """
        if hasattr(self, "tree_topology_") and self.tree_topology_:
            n_leaves = self.tree_topology_["n_leaves"]
            singleton_ratio = self.tree_topology_["singleton_leaf_ratio"]
            return int(np.ceil(n_leaves * (1.0 + singleton_ratio)))
        return super()._get_effective_params()

    def diagnose(self):
        report = super().diagnose()
        if hasattr(self, "tree_topology_") and self.tree_topology_:
            report["Tree Topology"] = self.tree_topology_
        return report


class DecisionTreeClassifier(_TreeDiagnosticsMixin, GlassBoxModel):
    """
    Transparent Decision Tree Classifier.
    Uses Information Theory (Gini Impurity or Entropy) to recursively split data.
    """

    def __init__(self, min_samples_split=2, max_depth=100, criterion="gini"):
        super().__init__()
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth

        if criterion not in ["gini", "entropy"]:
            raise ValueError("criterion must be 'gini' or 'entropy'")
        self.criterion = criterion
        self.root = None
        self.tree_topology_ = {}

    def _node_impurity(self, y):
        return self._gini(y) if self.criterion == "gini" else self._entropy(y)

    def check_assumptions(self, X, y):
        self.failure_modes = []

        # 1. Scale Invariance educational note
        variances = np.var(X, axis=0)
        if np.max(variances) / (np.min(variances) + 1e-9) > 10:
            self.failure_modes.append(
                "EDUCATIONAL NOTE: Massive variance gap detected, but it doesn't matter! "
                "Unlike PCA or KNN, Decision Trees are scale-invariant."
            )

        # 2. Class Imbalance check
        _, counts = np.unique(y, return_counts=True)
        if len(counts) > 1 and (np.max(counts) / np.min(counts)) > 4.0:
            self.failure_modes.append(
                "Class imbalance detected (>4:1 ratio). Greedy impurity splits may "
                "under-partition the minority class."
            )

        return self.failure_modes

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        self._store_dataset_stats(X)
        self.check_assumptions(X, y)

        self.n_classes_ = len(np.unique(y))
        self.root = self._grow_tree(X, y)
        self.is_fitted = True

        # Numeric 0-1 misclassification error enables GlassBoxModel.generalization_estimate
        preds = self.predict(X)
        self.training_error = round(float(np.mean(preds != y)), 4)

        # Post-fit structural inspection (fixes the depth-6 false negative)
        self.tree_topology_ = self._inspect_tree_topology()
        self._evaluate_post_fit_failure_modes()
        return self

    def _grow_tree(self, X, y, depth=0):
        n_samples, n_feats = X.shape
        n_labels = len(np.unique(y))
        impurity = float(self._node_impurity(y))

        if (
            depth >= self.max_depth
            or n_labels == 1
            or n_samples < self.min_samples_split
        ):
            leaf_value = self._most_common_label(y)
            return Node(value=leaf_value, n_samples=n_samples, impurity=impurity)

        feat_idxs = np.arange(n_feats)
        best_feat, best_thresh = self._best_split(X, y, feat_idxs)

        if best_feat is None:
            leaf_value = self._most_common_label(y)
            return Node(value=leaf_value, n_samples=n_samples, impurity=impurity)

        left_idxs, right_idxs = self._split(X[:, best_feat], best_thresh)
        if len(left_idxs) == 0 or len(right_idxs) == 0:
            leaf_value = self._most_common_label(y)
            return Node(value=leaf_value, n_samples=n_samples, impurity=impurity)

        left = self._grow_tree(X[left_idxs, :], y[left_idxs], depth + 1)
        right = self._grow_tree(X[right_idxs, :], y[right_idxs], depth + 1)

        return Node(
            best_feat,
            best_thresh,
            left,
            right,
            n_samples=n_samples,
            impurity=impurity,
        )

    def _best_split(self, X, y, feat_idxs):
        best_gain = 0.0
        split_idx, split_threshold = None, None

        for feat_idx in feat_idxs:
            X_column = X[:, feat_idx]

            if len(np.unique(X_column)) > 20:
                thresholds = np.percentile(X_column, np.linspace(5, 95, 20))
            else:
                thresholds = np.unique(X_column)

            for thr in thresholds:
                gain = self._information_gain(y, X_column, thr)

                if gain > best_gain:
                    best_gain = gain
                    split_idx = feat_idx
                    split_threshold = thr

        return split_idx, split_threshold

    def _information_gain(self, y, X_column, threshold):
        parent_impurity = self._node_impurity(y)

        left_idxs, right_idxs = self._split(X_column, threshold)
        if len(left_idxs) == 0 or len(right_idxs) == 0:
            return 0.0

        n = len(y)
        n_l, n_r = len(left_idxs), len(right_idxs)
        e_l, e_r = self._node_impurity(y[left_idxs]), self._node_impurity(y[right_idxs])

        child_impurity = (n_l / n) * e_l + (n_r / n) * e_r
        return parent_impurity - child_impurity

    def _split(self, X_column, split_thresh):
        left_idxs = np.argwhere(X_column <= split_thresh).flatten()
        right_idxs = np.argwhere(X_column > split_thresh).flatten()
        return left_idxs, right_idxs

    def _entropy(self, y):
        hist = np.bincount(y.astype(int))
        ps = hist / len(y)
        return -np.sum([p * np.log2(p) for p in ps if p > 0])

    def _gini(self, y):
        """Calculates Gini Impurity: 1 - sum(p_i^2)"""
        hist = np.bincount(y.astype(int))
        ps = hist / len(y)
        return 1.0 - np.sum(ps**2)

    def _most_common_label(self, y):
        return np.bincount(y.astype(int)).argmax()

    def predict(self, X):
        if not self.is_fitted:
            raise ValueError(
                "GlassBox Error: Model is not fitted yet. Call .fit() first."
            )
        return np.array([self._traverse_tree(x, self.root) for x in X])

    def _traverse_tree(self, x, node):
        if node.is_leaf_node():
            return node.value

        if x[node.feature] <= node.threshold:
            return self._traverse_tree(x, node.left)
        return self._traverse_tree(x, node.right)

    def explain(self):
        if not self.is_fitted:
            return "Model is not fitted."

        explanation = f"--- GlassBox Explanation: Decision Tree Logic (Criterion: {self.criterion.capitalize()}) ---\n"

        def print_tree(node, depth=0):
            indent = "  " * depth
            if node.is_leaf_node():
                return (
                    f"{indent}└── Predict Class: {node.value} "
                    f"(n={node.n_samples}, {self.criterion}={node.impurity:.3f})\n"
                )

            tree_str = (
                f"{indent}├── IF Feature {node.feature} <= {node.threshold:.4f} "
                f"(n={node.n_samples}):\n"
            )
            tree_str += print_tree(node.left, depth + 1)
            tree_str += (
                f"{indent}└── ELSE (Feature {node.feature} > {node.threshold:.4f}):\n"
            )
            tree_str += print_tree(node.right, depth + 1)
            return tree_str

        explanation += print_tree(self.root)
        return explanation


class DecisionTreeRegressor(_TreeDiagnosticsMixin, GlassBoxModel):
    """
    Transparent Decision Tree Regressor.
    Uses Variance Reduction (Mean Squared Error) to recursively split data
    and predicts the mean value at the leaves.
    """

    def __init__(self, min_samples_split=2, max_depth=100):
        super().__init__()
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth
        self.root = None
        self.tree_topology_ = {}

    def check_assumptions(self, X, y):
        self.failure_modes = []
        return self.failure_modes

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        self._store_dataset_stats(X)
        self.check_assumptions(X, y)

        self.root = self._grow_tree(X, y)
        self.is_fitted = True

        preds = self.predict(X)
        self.training_error = round(float(np.mean((y - preds) ** 2)), 4)

        self.tree_topology_ = self._inspect_tree_topology()
        self._evaluate_post_fit_failure_modes()
        return self

    def _grow_tree(self, X, y, depth=0):
        n_samples, n_feats = X.shape
        impurity = float(np.var(y))

        if (
            depth >= self.max_depth
            or n_samples < self.min_samples_split
            or impurity == 0.0
        ):
            leaf_value = float(np.mean(y))
            return Node(value=leaf_value, n_samples=n_samples, impurity=impurity)

        feat_idxs = np.arange(n_feats)
        best_feat, best_thresh = self._best_split(X, y, feat_idxs)

        if best_feat is None:
            return Node(value=float(np.mean(y)), n_samples=n_samples, impurity=impurity)

        left_idxs, right_idxs = self._split(X[:, best_feat], best_thresh)
        if len(left_idxs) == 0 or len(right_idxs) == 0:
            return Node(value=float(np.mean(y)), n_samples=n_samples, impurity=impurity)

        left = self._grow_tree(X[left_idxs, :], y[left_idxs], depth + 1)
        right = self._grow_tree(X[right_idxs, :], y[right_idxs], depth + 1)

        return Node(
            best_feat,
            best_thresh,
            left,
            right,
            n_samples=n_samples,
            impurity=impurity,
        )

    def _best_split(self, X, y, feat_idxs):
        best_variance_reduction = 0.0
        split_idx, split_threshold = None, None

        for feat_idx in feat_idxs:
            X_column = X[:, feat_idx]
            thresholds = np.unique(X_column)

            for thr in thresholds:
                reduction = self._variance_reduction(y, X_column, thr)

                if reduction > best_variance_reduction:
                    best_variance_reduction = reduction
                    split_idx = feat_idx
                    split_threshold = thr

        return split_idx, split_threshold

    def _variance_reduction(self, y, X_column, threshold):
        parent_variance = np.var(y)

        left_idxs, right_idxs = self._split(X_column, threshold)
        if len(left_idxs) == 0 or len(right_idxs) == 0:
            return 0.0

        n = len(y)
        n_l, n_r = len(left_idxs), len(right_idxs)
        var_l, var_r = np.var(y[left_idxs]), np.var(y[right_idxs])

        child_variance = (n_l / n) * var_l + (n_r / n) * var_r
        return parent_variance - child_variance

    def _split(self, X_column, split_thresh):
        left_idxs = np.argwhere(X_column <= split_thresh).flatten()
        right_idxs = np.argwhere(X_column > split_thresh).flatten()
        return left_idxs, right_idxs

    def predict(self, X):
        if not self.is_fitted:
            raise ValueError("GlassBox Error: Model not fitted yet.")
        return np.array([self._traverse_tree(x, self.root) for x in X])

    def _traverse_tree(self, x, node):
        if node.is_leaf_node():
            return node.value
        if x[node.feature] <= node.threshold:
            return self._traverse_tree(x, node.left)
        return self._traverse_tree(x, node.right)

    def explain(self):
        if not self.is_fitted:
            return "Model is not fitted."

        explanation = "--- GlassBox Explanation: Decision Tree Regressor ---\n"

        def print_tree(node, depth=0):
            indent = "  " * depth
            if node.is_leaf_node():
                return (
                    f"{indent}└── Predict Value (Mean): {node.value:.4f} "
                    f"(n={node.n_samples}, var={node.impurity:.4f})\n"
                )

            tree_str = (
                f"{indent}├── IF Feature {node.feature} <= {node.threshold:.4f} "
                f"(n={node.n_samples}):\n"
            )
            tree_str += print_tree(node.left, depth + 1)
            tree_str += (
                f"{indent}└── ELSE (Feature {node.feature} > {node.threshold:.4f}):\n"
            )
            tree_str += print_tree(node.right, depth + 1)
            return tree_str

        explanation += print_tree(self.root)
        return explanation
