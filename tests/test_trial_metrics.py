"""
Tests for trial_metrics.py
"""
import numpy as np
import pytest

from src.evaluation.trial_metrics import (
    compute_classification_metrics,
    expected_calibration_error,
    decision_curve_analysis,
)


class TestClassificationMetrics:
    def setup_method(self):
        np.random.seed(42)
        n = 500
        self.y_true = np.random.randint(0, 2, n)
        # Slightly better than random
        self.y_proba = np.clip(
            self.y_true * 0.6 + np.random.randn(n) * 0.2, 0.01, 0.99
        )

    def test_output_keys(self):
        metrics = compute_classification_metrics(self.y_true, self.y_proba)
        expected_keys = ["auroc", "auprc", "brier_score", "ece", "sensitivity"]
        for key in expected_keys:
            assert key in metrics, f"Missing key: {key}"

    def test_auroc_range(self):
        metrics = compute_classification_metrics(self.y_true, self.y_proba)
        assert 0.5 <= metrics["auroc"] <= 1.0

    def test_prefix(self):
        metrics = compute_classification_metrics(
            self.y_true, self.y_proba, prefix="test"
        )
        assert all(k.startswith("test_") for k in metrics.keys())


class TestECE:
    def test_perfect_calibration(self):
        """Perfectly calibrated model should have ECE ≈ 0."""
        # Create synthetic perfectly calibrated predictions
        y_proba = np.linspace(0.1, 0.9, 1000)
        y_true = (np.random.rand(1000) < y_proba).astype(int)
        ece = expected_calibration_error(y_true, y_proba, n_bins=10)
        assert ece < 0.10, f"ECE={ece:.4f} too high for calibrated predictions"

    def test_overconfident(self):
        """Overconfident model (all proba=1) should have high ECE."""
        y_true = np.random.randint(0, 2, 500)
        y_proba = np.ones(500)
        ece = expected_calibration_error(y_true, y_proba)
        # ECE = |1.0 - prevalence|
        assert ece > 0.3


class TestDecisionCurve:
    def test_output_columns(self):
        y_true = np.random.randint(0, 2, 200)
        y_proba = np.random.uniform(0, 1, 200)
        dc = decision_curve_analysis(y_true, y_proba)
        assert "threshold" in dc.columns
        assert "net_benefit_model" in dc.columns
        assert "net_benefit_treat_all" in dc.columns

    def test_treat_none_is_zero(self):
        y_true = np.random.randint(0, 2, 200)
        y_proba = np.random.uniform(0, 1, 200)
        dc = decision_curve_analysis(y_true, y_proba)
        assert (dc["net_benefit_treat_none"] == 0.0).all()
