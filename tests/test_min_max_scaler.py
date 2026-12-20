import numpy as np
import pytest

from glassboxml.preprocessing._min_max_scaler import MinMaxScaler


def test_min_max_scaler_default_range_and_inverse():
    X = np.array([[0.0, 10.0], [5.0, 20.0], [10.0, 30.0]])
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    assert np.allclose(X_scaled.min(axis=0), [0.0, 0.0])
    assert np.allclose(X_scaled.max(axis=0), [1.0, 1.0])
    assert np.allclose(scaler.inverse_transform(X_scaled), X)
    assert "MinMaxScaler" in scaler.explain()


def test_min_max_scaler_custom_range_and_constant_column():
    X = np.array([[1.0, 5.0], [3.0, 5.0], [5.0, 5.0]])
    scaler = MinMaxScaler(feature_range=(-1.0, 1.0))
    X_scaled = scaler.fit_transform(X)

    assert np.allclose(X_scaled[:, 0], [-1.0, 0.0, 1.0])
    # Constant column maps to lower bound of feature_range without NaN/Inf
    assert np.allclose(X_scaled[:, 1], [-1.0, -1.0, -1.0])


def test_min_max_scaler_validation_and_unfitted():
    with pytest.raises(ValueError, match="feature_range"):
        MinMaxScaler(feature_range=(5.0, 1.0))

    scaler = MinMaxScaler()
    with pytest.raises(ValueError, match="not fitted yet"):
        scaler.transform(np.zeros((2, 2)))

    with pytest.raises(ValueError, match="not fitted yet"):
        scaler.inverse_transform(np.zeros((2, 2)))

    scaler.fit(np.zeros((3, 2)))
    with pytest.raises(ValueError, match="2D array with 2 features"):
        scaler.transform(np.zeros((3, 3)))

    with pytest.raises(NotImplementedError):
        scaler.predict(np.zeros((3, 2)))

