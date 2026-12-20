import numpy as np

from glassboxml.core._base_model import GlassBoxModel


class MinMaxScaler(GlassBoxModel):
    """
    Scales features linearly to a given range (default [0, 1]).

    Formula:
        X_std = (X - X_min) / (X_max - X_min)
        X_scaled = X_std * (feature_max - feature_min) + feature_min
    """

    def __init__(self, feature_range=(0.0, 1.0)):
        super().__init__()
        if len(feature_range) != 2 or feature_range[0] >= feature_range[1]:
            raise ValueError(
                "feature_range must be a tuple (min, max) with min < max."
            )
        self.feature_range = feature_range
        self.data_min_ = None
        self.data_max_ = None
        self.data_range_ = None
        self.scale_ = None
        self.min_ = None

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError(
                "MinMaxScaler expects a 2D array of shape (n_samples, n_features)."
            )

        self._store_dataset_stats(X)
        self.data_min_ = np.min(X, axis=0)
        self.data_max_ = np.max(X, axis=0)
        self.data_range_ = self.data_max_ - self.data_min_

        # Prevent division by zero for constant columns
        safe_range = np.where(self.data_range_ == 0.0, 1.0, self.data_range_)
        f_min, f_max = self.feature_range
        self.scale_ = (f_max - f_min) / safe_range
        self.min_ = f_min - self.data_min_ * self.scale_

        self.is_fitted = True
        return self

    def transform(self, X):
        if not self.is_fitted:
            raise ValueError(
                "GlassBox Error: Model is not fitted yet. Call .fit() first."
            )
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.data_min_.shape[0]:
            raise ValueError(
                f"Expected 2D array with {self.data_min_.shape[0]} features."
            )
        return X * self.scale_ + self.min_

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)

    def inverse_transform(self, X):
        if not self.is_fitted:
            raise ValueError(
                "GlassBox Error: Model is not fitted yet. Call .fit() first."
            )
        X = np.asarray(X, dtype=np.float64)
        return (X - self.min_) / self.scale_

    def predict(self, X):
        raise NotImplementedError(
            "MinMaxScaler is a Transformer, not a Predictor. Use .transform() instead."
        )

    def explain(self):
        if not self.is_fitted:
            return "MinMaxScaler is not fitted yet."
        return (
            "--- GlassBox Explanation: MinMaxScaler ---\n"
            f"Target Range: {self.feature_range}\n"
            f"Data Min: {self.data_min_.tolist()}\n"
            f"Data Max: {self.data_max_.tolist()}\n"
            f"Scale Factor: {self.scale_.tolist()}"
        )

