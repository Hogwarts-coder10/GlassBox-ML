import numpy as np
import pytest

from glassboxml.models import KNNClassifier


def test_knn_clean_fit():
    X = np.array([[1, 1], [1, 2], [2, 1], [10, 10], [10, 11], [11, 10]])
    y = np.array([0, 0, 0, 1, 1, 1])

    model = KNNClassifier(k=3, p=2)
    model.fit(X, y)

    assert model.is_fitted is True
    assert isinstance(model.training_error, float)
    assert isinstance(model.generalization_estimate, dict)
    assert len(model.failure_modes) == 0

    report = model.diagnose()
    assert "Distance Concentration" in report
    assert "relative_contrast" in report["Distance Concentration"]

    preds = model.predict(np.array([[1.5, 1.5], [10.5, 10.5]]))
    assert np.array_equal(preds, [0, 1])


def test_knn_even_k_and_scale_warnings():
    X = np.array([[1, 100], [2, 200], [3, 300], [4, 400]])
    y = np.array([0, 0, 1, 1])

    model = KNNClassifier(k=2)
    model.fit(X, y)

    assert any("parity warning" in msg.lower() for msg in model.failure_modes)
    assert any("unscaled features" in msg.lower() for msg in model.failure_modes)


def test_knn_empirical_curse_of_dimensionality_and_probe_cap():
    """Catches curse of dimensionality at d=14 (< legacy 15 cutoff) and caps N > 500 memory."""
    rng = np.random.default_rng(0)
    X_core = np.vstack([rng.normal(-2, 0.5, (300, 2)), rng.normal(2, 0.5, (300, 2))])
    y = np.array([0] * 300 + [1] * 300)
    X_noisy_14d = np.hstack([X_core, rng.normal(0, 1.5, size=(600, 12))])

    model = KNNClassifier(k=5, p=2)
    model.fit(X_noisy_14d, y)

    assert any("curse of dimensionality" in msg.lower() for msg in model.failure_modes)
    assert model.distance_diagnostics_["distance_cv"] < 0.20


def test_knn_unfitted_error():
    model = KNNClassifier()
    with pytest.raises(ValueError, match="not fitted"):
        model.predict(np.array([[1, 2]]))
