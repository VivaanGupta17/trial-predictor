"""
Tests for feature_builder.py
"""
import numpy as np
import pandas as pd
import pytest

from src.data.feature_builder import (
    extract_phase_numeric,
    classify_therapeutic_area,
    classify_endpoint_type,
    compute_trial_duration_months,
    temporal_train_test_split,
)


class TestExtractPhaseNumeric:
    def test_single_phase(self):
        assert extract_phase_numeric(["Phase 2"]) == 2.0
        assert extract_phase_numeric(["Phase 3"]) == 3.0

    def test_multi_phase(self):
        result = extract_phase_numeric(["Phase 2", "Phase 3"])
        assert result == 2.5

    def test_none(self):
        assert extract_phase_numeric(None) is None

    def test_empty_list(self):
        assert extract_phase_numeric([]) is None


class TestClassifyTherapeuticArea:
    def test_oncology(self):
        assert classify_therapeutic_area(["Non-small cell lung cancer"]) == "oncology"
        assert classify_therapeutic_area(["Breast carcinoma"]) == "oncology"

    def test_cns(self):
        assert classify_therapeutic_area(["Alzheimer disease"]) == "cns"
        assert classify_therapeutic_area(["Major depressive disorder"]) == "cns"

    def test_cardiovascular(self):
        assert classify_therapeutic_area(["Heart failure"]) == "cardiovascular"

    def test_unknown(self):
        assert classify_therapeutic_area(["XYZ unknown disease"]) == "other"


class TestClassifyEndpointType:
    def test_biomarker(self):
        assert classify_endpoint_type(["Progression-free survival"]) == "biomarker"
        assert classify_endpoint_type(["Overall survival"]) == "biomarker"

    def test_subjective(self):
        assert classify_endpoint_type(["Pain score VAS"]) == "subjective"

    def test_clinical(self):
        assert classify_endpoint_type(["Complete remission rate"]) == "clinical"


class TestTrialDuration:
    def test_valid_dates(self):
        duration = compute_trial_duration_months("2020-01-01", "2022-01-01")
        assert duration is not None
        assert 23 < duration < 25  # ~24 months

    def test_none_dates(self):
        assert compute_trial_duration_months(None, "2022-01-01") is None
        assert compute_trial_duration_months("2020-01-01", None) is None


class TestTemporalSplit:
    def setup_method(self):
        n = 100
        self.X = pd.DataFrame(
            np.random.randn(n, 5),
            columns=["f1", "f2", "f3", "f4", "f5"],
        )
        self.y = pd.Series(np.random.randint(0, 2, n))
        self.years = pd.Series(
            list(range(2010, 2020)) * 10, dtype=int
        )

    def test_split_sizes(self):
        X_tr, X_te, y_tr, y_te = temporal_train_test_split(
            self.X, self.y, self.years, cutoff_year=2017, gap_years=1
        )
        assert len(X_tr) > 0
        assert len(X_te) > 0
        assert len(X_tr) + len(X_te) <= len(self.X)

    def test_no_leakage(self):
        """Test temporal split: training must not contain years >= cutoff."""
        X_tr, X_te, y_tr, y_te = temporal_train_test_split(
            self.X, self.y, self.years, cutoff_year=2017, gap_years=1
        )
        # Train indices should map to years < 2017
        train_years = self.years[X_tr.index]
        assert (train_years < 2017).all(), "Training data contains future years"
