from unittest.mock import patch

import numpy as np

from glassboxml.metrics import (
    accuracy_score,
    build_confusion_matrix,
    classification_report,
    confusion_matrix,
    f1_score,
    precision,
    recall,
)
from glassboxml.metrics._confusion_matrix import plot_confusion_matrix
from glassboxml.metrics._metrics import (
    accuracy,
    classification_report as detailed_classification_report,
)
from glassboxml.metrics._regression import mean_squared_error, r2_score


# ---------------------------------------------------------
# _classification.py Tests
# ---------------------------------------------------------
def test_accuracy_score_and_report():
    y_true = np.array([1, 0, 1, 1, 0])
    y_pred = np.array([1, 0, 0, 1, 0])

    assert np.isclose(accuracy_score(y_true, y_pred), 0.8)

    report = classification_report(y_true, y_pred)
    assert "Total Test Samples : 5" in report
    assert "Correct Predictions: 4" in report
    assert "Mistakes Made      : 1" in report
    assert "80.00%" in report


# ---------------------------------------------------------
# _metrics.py Tests (binary TP/FP/TN/FN)
# ---------------------------------------------------------
def test_binary_confusion_matrix_and_metrics():
    # TP=2, FP=1, TN=2, FN=1
    y_true = np.array([1, 1, 1, 0, 0, 0])
    y_pred = np.array([1, 1, 0, 1, 0, 0])

    tp, fp, tn, fn = confusion_matrix(y_true, y_pred)
    assert (tp, fp, tn, fn) == (2, 1, 2, 1)
    assert np.isclose(accuracy(y_true, y_pred), 4 / 6)
    assert np.isclose(precision(y_true, y_pred), 2 / 3)
    assert np.isclose(recall(y_true, y_pred), 2 / 3)
    assert np.isclose(f1_score(y_true, y_pred), 2 / 3)


def test_binary_metrics_zero_division_and_warnings():
    # Imbalanced: model always predicts 0 -> high accuracy, 0 precision/recall
    y_true = np.array([0] * 19 + [1])
    y_pred = np.zeros(20, dtype=int)

    assert precision(y_true, y_pred) == 0.0
    assert recall(y_true, y_pred) == 0.0
    assert f1_score(y_true, y_pred) == 0.0

    report = detailed_classification_report(y_true, y_pred)
    assert "THE ACCURACY PARADOX" in report
    assert "MODEL FAILURE" in report


# ---------------------------------------------------------
# _confusion_matrix.py Tests (multiclass matrix + plot)
# ---------------------------------------------------------
def test_build_confusion_matrix_multiclass():
    y_true = np.array([0, 1, 2, 2, 0])
    y_pred = np.array([0, 2, 2, 1, 0])

    matrix, labels = build_confusion_matrix(y_true, y_pred)
    expected = np.array([
        [2, 0, 0],
        [0, 0, 1],
        [0, 1, 1],
    ])
    assert np.array_equal(labels, np.array([0, 1, 2]))
    assert np.array_equal(matrix, expected)


@patch("glassboxml.metrics._confusion_matrix.plt.show")
def test_plot_confusion_matrix_runs_headless(mock_show):
    y_true = np.array([0, 1, 1, 0])
    y_pred = np.array([0, 1, 0, 0])
    plot_confusion_matrix(y_true, y_pred, title="Test Matrix")
    mock_show.assert_called_once()


# ---------------------------------------------------------
# _regression.py Tests
# ---------------------------------------------------------
def test_regression_metrics():
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.0, 2.0, 3.0, 4.0])
    assert mean_squared_error(y_true, y_pred) == 0.0
    assert r2_score(y_true, y_pred) == 1.0

    y_mean = np.full_like(y_true, np.mean(y_true))
    assert np.isclose(r2_score(y_true, y_mean), 0.0)
    assert np.isclose(mean_squared_error(y_true, y_mean), 1.25)

    # Constant target edge case (ss_tot == 0)
    y_const = np.array([5.0, 5.0, 5.0])
    assert r2_score(y_const, y_const) == 0.0

