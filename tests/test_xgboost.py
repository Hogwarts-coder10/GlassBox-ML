import numpy as np
import pytest

from glassboxml.core._pipeline import Pipeline
from glassboxml.models._xgboost import XGBoost
from glassboxml.preprocessing._min_max_scaler import MinMaxScaler


def test_xgboost_regression_and_diagnostics():
    rng = np.random.default_rng(42)
    X = rng.uniform(-3, 3, size=(80, 1))
    y = X[:, 0] ** 2

    model = XGBoost(
        n_estimators=40,
        learning_rate=0.2,
        max_depth=3,
        reg_lambda=1.0,
        task="regression",
    )
    model.fit(X, y)
    preds = model.predict(X)

    mse = np.mean((preds - y) ** 2)
    assert mse < 0.5
    assert len(model.trees_) == 40
    assert model.loss_history[-1] < model.loss_history[0]
    assert model._get_effective_params() > 1

    est = model.generalization_estimate
    assert est["effective_parameters"] == model._get_effective_params()
    assert est["n_samples"] == 80
    assert "XGBoost" in model.explain()


def test_xgboost_binary_classification():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(80, 2))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)

    model = XGBoost(
        n_estimators=30,
        learning_rate=0.2,
        max_depth=2,
        task="classification",
    )
    model.fit(X, y)
    preds = model.predict(X)
    proba = model.predict_proba(X)

    assert np.mean(preds == y) >= 0.85
    assert proba.shape == (80, 2)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert np.isclose(model.feature_importances_.sum(), 1.0)


def test_xgboost_in_pipeline_with_min_max_scaler():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 100, size=(50, 2))
    y = (X[:, 0] > 50).astype(int)

    pipe = Pipeline([
        ("scaler", MinMaxScaler()),
        ("xgb", XGBoost(n_estimators=20, max_depth=2, task="classification")),
    ])
    pipe.fit(X, y)
    preds = pipe.predict(X)

    assert preds.shape == (50,)
    assert np.mean(preds == y) >= 0.9
    assert "MinMaxScaler" in pipe.explain()
    assert "XGBoost" in pipe.explain()


def test_xgboost_validation_and_unfitted():
    with pytest.raises(ValueError, match="task must be"):
        XGBoost(task="clustering")

    model = XGBoost(task="regression")
    with pytest.raises(ValueError, match="not fitted yet"):
        model.predict(np.zeros((2, 2)))

    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([0.0, 1.0, 2.0])
    model.fit(X, y)
    with pytest.raises(ValueError, match="classification"):
        model.predict_proba(X)

