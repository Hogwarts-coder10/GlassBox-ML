from unittest.mock import patch

import numpy as np

from glassboxml.diagnostics import (
    DataInspector,
    FairnessAnalyzer,
    LearningCurveAnalyzer,
)


# ---------------------------------------------------------
# Minimal Mock Model for LearningCurveAnalyzer
# ---------------------------------------------------------
class _MockMeanModel:
    def fit(self, X, y):
        self.mean_ = np.mean(y)
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)


class _MockMajorityClassifier:
    def fit(self, X, y):
        vals, counts = np.unique(y, return_counts=True)
        self.majority_ = vals[np.argmax(counts)]
        return self

    def predict(self, X):
        return np.full(len(X), self.majority_)


# ---------------------------------------------------------
# FairnessAnalyzer Tests
# ---------------------------------------------------------
def test_fairness_consistent_groups():
    y_true = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    y_pred = np.array([1, 0, 1, 0, 1, 0, 1, 1])
    groups = np.array([0, 0, 0, 0, 1, 1, 1, 1])

    report = FairnessAnalyzer.check_disparate_impact(
        y_true, y_pred, groups, group_names=["GroupA", "GroupB"]
    )
    assert "GroupA Accuracy: 100.00%" in report
    assert "GroupB Accuracy: 75.00%" in report
    assert "[WARNING]" in report  # gap is 25% > 15%


def test_fairness_low_gap_ok():
    y_true = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    y_pred = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    groups = np.array([0, 0, 0, 0, 1, 1, 1, 1])

    report = FairnessAnalyzer.check_disparate_impact(y_true, y_pred, groups)
    assert "Maximum Accuracy Gap Between Groups: 0.00%" in report
    assert "[OK]" in report


# ---------------------------------------------------------
# DataInspector Tests
# ---------------------------------------------------------
def test_detect_data_leakage_flags_correlated_feature():
    rng = np.random.default_rng(42)
    y = np.arange(50, dtype=float)
    X = np.column_stack([
        y * 2.0,                  # perfectly correlated (leakage)
        rng.normal(size=50),      # noise
        np.ones(50),              # constant column (should be skipped)
    ])

    report = DataInspector.detect_data_leakage(
        X, y, feature_names=["leaked", "noise", "const"], threshold=0.95
    )
    assert "LEAKAGE ALERT" in report
    assert "leaked" in report
    assert "noise" not in report
    assert "const" not in report


def test_detect_data_leakage_clean_data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 3))
    y = rng.normal(size=100)

    report = DataInspector.detect_data_leakage(X, y, threshold=0.95)
    assert "No obvious data leakage" in report


def test_detect_imbalance():
    y = np.array([0] * 9 + [1] * 1)
    report = DataInspector.detect_imbalance(y, threshold=0.20)
    assert "Class 0: 90.0%" in report
    assert "Class 1: 10.0%" in report
    assert "WARNING" in report

    y_bal = np.array([0] * 5 + [1] * 5)
    report_bal = DataInspector.detect_imbalance(y_bal, threshold=0.20)
    assert "WARNING" not in report_bal


# ---------------------------------------------------------
# LearningCurveAnalyzer Tests
# ---------------------------------------------------------
def test_learning_curve_regression_and_classification():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(50, 2))
    y_reg = rng.normal(size=50)
    y_clf = rng.integers(0, 2, size=50)

    sizes, tr_err, val_err = LearningCurveAnalyzer.generate_curve(
        _MockMeanModel(), X, y_reg, is_classifier=False, n_splits=4, test_size=0.2
    )
    assert len(sizes) == 4
    assert len(tr_err) == 4
    assert len(val_err) == 4
    assert sizes[-1] == 40

    sizes_c, tr_c, val_c = LearningCurveAnalyzer.generate_curve(
        _MockMajorityClassifier(), X, y_clf, is_classifier=True, n_splits=3, test_size=0.2
    )
    assert len(sizes_c) == 3
    assert all(0.0 <= e <= 1.0 for e in tr_c + val_c)


@patch("glassboxml.diagnostics._learning_curve.plt.show")
def test_learning_curve_plot_runs_headless(mock_show):
    LearningCurveAnalyzer.plot_curve([10, 20, 30], [0.1, 0.12, 0.15], [0.2, 0.18, 0.16])
    mock_show.assert_called_once()

