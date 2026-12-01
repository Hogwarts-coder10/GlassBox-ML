import numpy as np
import pytest

from glassboxml.models import DecisionTreeClassifier, DecisionTreeRegressor


def test_decision_tree_classifier_clean_fit():
    X = np.array([[1, 2], [2, 3], [3, 4], [10, 11], [11, 12], [12, 13]])
    y = np.array([0, 0, 0, 1, 1, 1])

    model = DecisionTreeClassifier(max_depth=3)
    model.fit(X, y)

    assert model.is_fitted is True
    assert isinstance(model.training_error, float)
    assert isinstance(model.generalization_estimate, dict)
    assert len(model.failure_modes) == 0

    preds = model.predict(X)
    assert np.array_equal(preds, y)


def test_decision_tree_post_fit_leaf_fragmentation_and_generalization():
    """Verifies depth-6 overfitting on noisy data is caught via post-fit leaf topology."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(120, 4))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    flip_idx = rng.choice(120, size=18, replace=False)
    y[flip_idx] = 1 - y[flip_idx]

    model = DecisionTreeClassifier(max_depth=6, min_samples_split=2)
    model.fit(X, y)

    report = model.diagnose()
    assert "Tree Topology" in report
    assert report["Tree Topology"]["n_leaves"] >= 6
    assert any(
        "fragmentation" in msg.lower() or "collapse" in msg.lower()
        for msg in model.failure_modes
    )
    assert isinstance(model.generalization_estimate, dict)
    assert model.generalization_estimate["overfitting_risk"] in {"Moderate", "High"}


def test_decision_tree_scale_invariance_note():
    X = np.array([[1, 10000], [2, 20000], [10, 80000], [11, 90000]])
    y = np.array([0, 0, 1, 1])

    model = DecisionTreeClassifier(max_depth=2)
    model.fit(X, y)

    assert any("scale-invariant" in msg.lower() for msg in model.failure_modes)


def test_decision_tree_regressor():
    X = np.array([[1], [2], [3], [4], [5], [6]])
    y = np.array([10.0, 10.0, 10.0, 50.0, 50.0, 50.0])

    model = DecisionTreeRegressor(max_depth=2)
    model.fit(X, y)

    assert isinstance(model.training_error, float)
    assert isinstance(model.generalization_estimate, dict)
    preds = model.predict(np.array([[1.5], [5.5]]))
    assert np.allclose(preds, [10.0, 50.0])


def test_decision_tree_unfitted_error():
    model = DecisionTreeClassifier()
    with pytest.raises(ValueError, match="not fitted"):
        model.predict(np.array([[1, 2]]))
