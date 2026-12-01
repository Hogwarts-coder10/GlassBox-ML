import numpy as np
import pytest

from glassboxml.models import SVM, SupportVectorRegressor


def test_svm_clean_classification():
    X = np.array([[-2, -2], [-2, -1], [-1, -2], [2, 2], [2, 1], [1, 2]])
    y = np.array([0, 0, 0, 1, 1, 1])

    model = SVM(learning_rate=0.01, lambda_param=0.01, n_iters=50)
    model.fit(X, y)

    assert model.is_fitted is True
    assert len(model.loss_history) == 50
    assert isinstance(model.training_error, float)
    assert isinstance(model.generalization_estimate, dict)
    assert len(model.failure_modes) == 0

    report = model.diagnose()
    assert "Optimization Telemetry" in report
    assert report["Optimization Telemetry"]["root_cause"] == "Nominal convergence"

    preds = model.predict(np.array([[-1.5, -1.5], [1.5, 1.5]]))
    assert np.array_equal(preds, [0, 1])


def test_svm_unscaled_warning_and_causal_telemetry():
    X = np.array([[1, 1000], [1.5, 1200], [5, 5000], [5.5, 5200]])
    y = np.array([0, 0, 1, 1])

    model = SVM(learning_rate=0.01, n_iters=50)
    model.fit(X, y)

    assert any("unscaled data" in msg.lower() for msg in model.failure_modes)
    telemetry = model.diagnose()["Optimization Telemetry"]
    assert "unscaled feature variance" in telemetry["root_cause"].lower()


def test_svm_multiclass_error():
    X = np.array([[1, 2], [3, 4], [5, 6]])
    y = np.array([0, 1, 2])

    model = SVM()
    with pytest.raises(ValueError, match="binary classification"):
        model.fit(X, y)


def test_svr_clean_regression():
    X = np.array([[1], [2], [3], [4], [5]])
    y = np.array([2.0, 4.0, 6.0, 8.0, 10.0])

    model = SupportVectorRegressor(learning_rate=0.01, epsilon=0.1, n_iters=50)
    model.fit(X, y)

    assert model.is_fitted is True
    assert len(model.loss_history) == 50
    assert isinstance(model.training_error, float)
    assert isinstance(model.generalization_estimate, dict)
    assert "Optimization Telemetry" in model.diagnose()

    preds = model.predict(np.array([[2.5], [4.5]]))
    assert preds.shape == (2,)
