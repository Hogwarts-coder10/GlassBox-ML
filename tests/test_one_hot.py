import numpy as np
import pytest
import scipy.sparse as sp

from glassboxml.preprocessing._one_hot import OneHotEncoder


@pytest.fixture
def sample_categories():
    return np.array([
        ["Pfizer", "Cold"],
        ["Moderna", "Cold"],
        ["J&J", "Room"],
    ])


def test_one_hot_dual_engine_parity(sample_categories):
    sparse_enc = OneHotEncoder(mode="sparse")
    dense_enc = OneHotEncoder(mode="dense")

    X_s = sparse_enc.fit_transform(sample_categories)
    X_d = dense_enc.fit_transform(sample_categories)

    assert isinstance(X_s, sp.csr_matrix)
    assert isinstance(X_d, np.ndarray)
    assert X_d.shape == (3, 5)
    assert np.allclose(X_s.toarray(), X_d)
    assert "SciPy CSR" in sparse_enc.explain()
    assert "NumPy Dense" in dense_enc.explain()


def test_one_hot_handle_unknown():
    X_train = np.array([["A"], ["B"]])
    X_test = np.array([["A"], ["C"]])

    enc_err = OneHotEncoder(handle_unknown="error").fit(X_train)
    with pytest.raises(ValueError, match="unknown category"):
        enc_err.transform(X_test)

    enc_ign = OneHotEncoder(mode="dense", handle_unknown="ignore").fit(X_train)
    out = enc_ign.transform(X_test)
    assert np.allclose(out[0], [1.0, 0.0])
    assert np.allclose(out[1], [0.0, 0.0])


def test_one_hot_validation_and_unfitted(sample_categories):
    with pytest.raises(ValueError, match="mode must be"):
        OneHotEncoder(mode="invalid")

    with pytest.raises(ValueError, match="handle_unknown must be"):
        OneHotEncoder(handle_unknown="drop")

    enc = OneHotEncoder()
    with pytest.raises(ValueError, match="not fitted yet"):
        enc.transform(sample_categories)

    enc.fit(sample_categories)
    with pytest.raises(ValueError, match="Expected 2D array with 2 columns"):
        enc.transform(np.array([["Pfizer"]]))

    with pytest.raises(NotImplementedError):
        enc.predict(sample_categories)

