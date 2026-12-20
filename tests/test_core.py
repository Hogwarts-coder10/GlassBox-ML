import numpy as np
import pytest

from glassboxml.core._base_model import GlassBoxModel
from glassboxml.core._model_selection import train_test_split
from glassboxml.core._optimizer import GradientDescent, Momentum


# ---------------------------------------------------------
# Minimal Concrete Subclass for Testing GlassBoxModel
# ---------------------------------------------------------
class _DummyLinearModel(GlassBoxModel):
    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        self._store_dataset_stats(X)
        self.coef_ = np.ones(X.shape[1], dtype=np.float64)
        self.intercept_ = 0.0
        self.training_error = 0.2
        self._record_step(0.5, np.zeros(X.shape[1]))
        self._record_step(0.2, np.zeros(X.shape[1]))
        self.is_fitted = True
        return self

    def predict(self, X):
        return self.decision_function(X)

    def explain(self):
        return "DummyLinearModel"


# ---------------------------------------------------------
# GlassBoxModel & generalization_estimate Tests
# ---------------------------------------------------------
def test_base_model_unfitted_errors():
    model = _DummyLinearModel()
    assert "not fitted" in model.generalization_estimate["status"].lower()
    with pytest.raises(ValueError, match="not fitted yet"):
        model.decision_function(np.zeros((2, 2)))


def test_base_model_generalization_estimate_and_diagnose():
    X = np.ones((100, 2))
    y = np.ones(100)
    model = _DummyLinearModel().fit(X, y)

    est = model.generalization_estimate
    assert est["training_error"] == 0.2
    assert est["effective_parameters"] == 3  # 2 coefs + 1 intercept
    assert est["n_samples"] == 100
    assert est["overfitting_risk"] == "Low"
    assert est["estimated_test_error"] > est["training_error"]

    diag = model.diagnose()
    assert diag["Optimization Steps"] == 2
    assert "Generalization Estimate" in diag


def test_base_model_high_complexity_returns_inf():
    X = np.ones((2, 5))  # n_params (6) >= n_samples (2)
    y = np.ones(2)
    model = _DummyLinearModel().fit(X, y)

    est = model.generalization_estimate
    assert est["overfitting_risk"] == "High"
    assert np.isinf(est["estimated_test_error"])


# ---------------------------------------------------------
# train_test_split Tests
# ---------------------------------------------------------
def test_train_test_split_shapes_and_reproducibility():
    X = np.arange(20).reshape(10, 2)
    y = np.arange(10)

    X_tr1, X_te1, y_tr1, y_te1 = train_test_split(X, y, test_size=0.2, random_state=42)
    X_tr2, X_te2, y_tr2, y_te2 = train_test_split(X, y, test_size=0.2, random_state=42)

    assert X_tr1.shape == (8, 2)
    assert X_te1.shape == (2, 2)
    assert y_tr1.shape == (8,)
    assert y_te1.shape == (2,)
    assert np.array_equal(X_tr1, X_tr2)
    assert np.array_equal(y_te1, y_te2)


def test_train_test_split_no_shuffle():
    X = np.arange(10)
    X_train, X_test = train_test_split(X, test_size=0.3, shuffle=False)
    assert np.array_equal(X_train, np.arange(7))
    assert np.array_equal(X_test, np.arange(7, 10))


def test_train_test_split_validation_errors():
    with pytest.raises(ValueError, match="At least one array"):
        train_test_split()

    with pytest.raises(ValueError, match="same number of samples"):
        train_test_split(np.zeros((5, 2)), np.zeros(4))


# ---------------------------------------------------------
# Optimizer Tests
# ---------------------------------------------------------
def test_gradient_descent_update():
    opt = GradientDescent(learning_rate=0.1)
    coef = np.array([1.0, 2.0])
    intercept = 0.5
    dw = np.array([2.0, -1.0])
    db = 0.5

    new_coef, new_intercept = opt.update(coef.copy(), intercept, dw, db)
    assert np.allclose(new_coef, [0.8, 2.1])
    assert np.isclose(new_intercept, 0.45)


def test_momentum_update_accumulates_velocity():
    opt = Momentum(learning_rate=0.1, beta=0.9)
    coef = np.array([1.0, 1.0])
    intercept = 0.0
    dw = np.array([1.0, 1.0])
    db = 1.0

    # Step 1: v_dw = 0.1 * dw
    c1, b1 = opt.update(coef.copy(), intercept, dw, db)
    assert np.allclose(opt.v_dw, [0.1, 0.1])
    assert np.isclose(opt.v_db, 0.1)
    assert np.allclose(c1, [0.99, 0.99])

    # Step 2: v_dw = 0.9 * 0.1 + 0.1 * 1.0 = 0.19
    c2, b2 = opt.update(c1.copy(), b1, dw, db)
    assert np.allclose(opt.v_dw, [0.19, 0.19])
    assert np.isclose(opt.v_db, 0.19)
    assert np.allclose(c2, c1 - 0.1 * 0.19)

