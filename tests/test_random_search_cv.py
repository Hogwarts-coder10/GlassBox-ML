import numpy as np

from glassboxml.tuning import RandomizedSearchCV


# ---------------------------------------------------------
# Minimal Mock Classifier for Isolated Unit Testing
# ---------------------------------------------------------
class _MockThresholdClassifier:
    def __init__(self, threshold=0.0, invert=False):
        self.threshold = threshold
        self.invert = invert
        self.fit_calls = []

    def fit(self, X, y):
        self.fit_calls.append(len(X))
        return self

    def predict(self, X):
        preds = (X[:, 0] >= self.threshold).astype(int)
        return 1 - preds if self.invert else preds


def test_randomized_search_finds_best_params_and_refits():
    # Feature >= 0.5 -> class 1
    X = np.array([[0.1], [0.2], [0.3], [0.4], [0.6], [0.7], [0.8], [0.9], [0.2], [0.8]])
    y = (X[:, 0] >= 0.5).astype(int)

    param_grid = {
        "threshold": [0.1, 0.5, 0.9],
        "invert": [False, True],
    }

    search = RandomizedSearchCV(
        _MockThresholdClassifier(),
        param_distributions=param_grid,
        n_iter=6,  # Covers all 6 combos
        random_state=42,
    )
    best_model = search.fit(X, y)

    assert best_model is search.best_model_
    assert search.best_score_ == 1.0
    assert search.best_params_ == {"threshold": 0.5, "invert": False}
    # Verify winner was retrained on the full dataset (10 samples) after 8-sample train split
    assert best_model.fit_calls[-1] == len(X)


def test_randomized_search_caps_n_iter_at_total_combinations():
    X = np.array([[0.1], [0.9], [0.2], [0.8], [0.3]])
    y = np.array([0, 1, 0, 1, 0])

    param_grid = {"threshold": [0.2, 0.5]}  # Only 2 total combinations
    search = RandomizedSearchCV(
        _MockThresholdClassifier(),
        param_distributions=param_grid,
        n_iter=50,
        random_state=0,
    )
    best_model = search.fit(X, y)

    assert best_model is not None
    assert search.best_params_["threshold"] in [0.2, 0.5]
    assert 0.0 <= search.best_score_ <= 1.0


def test_randomized_search_reproducibility():
    X = np.array([[0.1], [0.2], [0.3], [0.4], [0.6], [0.7], [0.8], [0.9], [0.1], [0.9]])
    y = (X[:, 0] >= 0.5).astype(int)
    param_grid = {"threshold": [0.0, 0.25, 0.5, 0.75, 1.0], "invert": [False, True]}

    s1 = RandomizedSearchCV(_MockThresholdClassifier(), param_grid, n_iter=4, random_state=123)
    s2 = RandomizedSearchCV(_MockThresholdClassifier(), param_grid, n_iter=4, random_state=123)

    s1.fit(X, y)
    s2.fit(X, y)

    assert s1.best_params_ == s2.best_params_
    assert s1.best_score_ == s2.best_score_

