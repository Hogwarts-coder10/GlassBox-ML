import numpy as np
import scipy.sparse as sp

from glassboxml.core._base_model import GlassBoxModel


class OneHotEncoder(GlassBoxModel):
    """
    Encode categorical 2D feature matrices as one-hot binary columns.
    Supports both 'sparse' (SciPy CSR) and 'dense' (NumPy) engines.
    """

    def __init__(self, mode="sparse", handle_unknown="error"):
        super().__init__()
        if mode not in ("dense", "sparse"):
            raise ValueError("mode must be either 'dense' or 'sparse'.")
        if handle_unknown not in ("error", "ignore"):
            raise ValueError("handle_unknown must be either 'error' or 'ignore'.")
        self.mode = mode
        self.handle_unknown = handle_unknown
        self.categories_ = None
        self.feature_offsets_ = None
        self.n_features_out_ = None

    def fit(self, X, y=None):
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError("OneHotEncoder expects a 2D array of features (X).")

        self.dataset_stats_ = {
            "n_samples": X.shape[0],
            "n_features": X.shape[1],
        }
        self.categories_ = [np.unique(X[:, col]) for col in range(X.shape[1])]
        lengths = [len(c) for c in self.categories_]
        self.feature_offsets_ = np.append(0, np.cumsum(lengths))
        self.n_features_out_ = int(self.feature_offsets_[-1])
        self.is_fitted = True
        return self

    def transform(self, X):
        if not self.is_fitted:
            raise ValueError(
                "GlassBox Error: Model is not fitted yet. Call .fit() first."
            )
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != len(self.categories_):
            raise ValueError(
                f"Expected 2D array with {len(self.categories_)} columns."
            )

        n_samples = X.shape[0]
        rows, cols, data = [], [], []

        for col_idx in range(X.shape[1]):
            known = self.categories_[col_idx]
            offset = self.feature_offsets_[col_idx]
            for row_idx, val in enumerate(X[:, col_idx]):
                matches = np.where(known == val)[0]
                if len(matches) > 0:
                    rows.append(row_idx)
                    cols.append(int(offset + matches[0]))
                    data.append(1.0)
                elif self.handle_unknown == "error":
                    raise ValueError(
                        f"Found unknown category '{val}' in column {col_idx}."
                    )

        sparse_mat = sp.csr_matrix(
            (data, (rows, cols)),
            shape=(n_samples, self.n_features_out_),
            dtype=np.float64,
        )
        return sparse_mat if self.mode == "sparse" else sparse_mat.toarray()

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)

    def predict(self, X):
        raise NotImplementedError(
            "OneHotEncoder is a Transformer, not a Predictor. Use .transform() instead."
        )

    def explain(self):
        if not self.is_fitted:
            return "OneHotEncoder is not fitted yet."
        engine = "SciPy CSR" if self.mode == "sparse" else "NumPy Dense"
        lines = [
            "--- GlassBox Explanation: OneHotEncoder ---",
            f"Active Engine: {engine}",
            f"Original Features: {len(self.categories_)}",
            f"Expanded Columns: {self.n_features_out_}",
        ]
        for i, cats in enumerate(self.categories_):
            lines.append(
                f"  Feature {i}: {cats.tolist()} (offset {self.feature_offsets_[i]})"
            )
        return "\n".join(lines)

