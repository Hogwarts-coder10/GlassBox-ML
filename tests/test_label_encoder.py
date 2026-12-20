import numpy as np
import pytest

from glassboxml.preprocessing import LabelEncoder


def test_label_encoder_fit_transform_and_inverse():
    y = ["Adequate", "Restock", "Critical", "Adequate", "Critical"]
    enc = LabelEncoder()
    encoded = enc.fit_transform(y)

    # np.unique sorts alphabetically: Adequate=0, Critical=1, Restock=2
    assert enc.classes_.tolist() == ["Adequate", "Critical", "Restock"]
    assert encoded.tolist() == [0, 2, 1, 0, 1]
    assert enc.inverse_transform(encoded).tolist() == y
    assert "LabelEncoder" in enc.explain()


def test_label_encoder_unseen_and_out_of_bounds():
    enc = LabelEncoder().fit(["A", "B"])

    with pytest.raises(ValueError, match="unseen labels"):
        enc.transform(["A", "C"])

    with pytest.raises(ValueError, match="out-of-bounds"):
        enc.inverse_transform([0, 2])

    with pytest.raises(ValueError, match="out-of-bounds"):
        enc.inverse_transform([-1])


def test_label_encoder_validation_and_unfitted():
    enc = LabelEncoder()

    with pytest.raises(ValueError, match="Call fit\\(\\) before transform"):
        enc.transform(["A"])

    with pytest.raises(ValueError, match="Call fit\\(\\) before inverse_transform"):
        enc.inverse_transform([0])

    with pytest.raises(ValueError, match="1D array"):
        enc.fit([["A", "B"], ["C", "D"]])

    enc.fit(["A", "B"])
    with pytest.raises(ValueError, match="1D array"):
        enc.transform([["A"], ["B"]])

    with pytest.raises(NotImplementedError):
        enc.predict(np.zeros((2, 2)))

