import numpy as np
import pytest

from glassboxml.preprocessing import PolynomialFeatures, StandardScaler


def test_standard_scaler_zero_mean_unit_variance():
    X = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    assert np.allclose(np.mean(X_scaled, axis=0), [0.0, 0.0])
    assert np.allclose(np.std(X_scaled, axis=0), [1.0, 1.0])
    assert "StandardScaler" in scaler.explain()


def test_standard_scaler_constant_column():
    X = np.array([[1.0, 5.0], [3.0, 5.0], [5.0, 5.0]])
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    assert np.allclose(X_scaled[:, 1], [0.0, 0.0, 0.0])
    assert not np.any(np.isnan(X_scaled))


def test_standard_scaler_unfitted():
    scaler = StandardScaler()
    with pytest.raises(ValueError, match="not been fitted yet"):
        scaler.transform(np.zeros((2, 2)))
    assert scaler.explain() == "Scaler is not fitted."


def test_polynomial_features_transform_and_warnings(capsys):
    X = np.array([[2.0], [3.0], [4.0]])
    poly = PolynomialFeatures(degree=3)
    X_poly = poly.fit_transform(X)

    expected = np.array([
        [2.0, 4.0, 8.0],
        [3.0, 9.0, 27.0],
        [4.0, 16.0, 64.0],
    ])
    assert np.allclose(X_poly, expected)
    # degree (3) >= n_samples (3) triggers FATAL WARNING
    assert "FATAL WARNING" in capsys.readouterr().out

    poly_high = PolynomialFeatures(degree=6)
    poly_high.transform(np.ones((10, 1)))
    assert "CAPACITY WARNING" in capsys.readouterr().out

