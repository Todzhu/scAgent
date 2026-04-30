"""Tests for utility functions."""

from __future__ import annotations

import numpy as np

from scagent.utils import compute_mad, estimate_doublet_rate, mad_based_outlier


class TestComputeMad:
    def test_constant_array(self):
        assert compute_mad(np.array([5.0, 5.0, 5.0])) == 0.0

    def test_symmetric_array(self):
        values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        mad = compute_mad(values)
        assert mad == 1.0


class TestMadBasedOutlier:
    def test_no_outliers(self):
        values = np.array([10.0, 11.0, 10.5, 10.2, 10.8])
        lower, upper, mask = mad_based_outlier(values, n_mads=5.0)
        assert not mask.any()

    def test_detects_extreme_outlier(self):
        values = np.array([10.0, 10.0, 10.0, 10.0, 100.0])
        lower, upper, mask = mad_based_outlier(values, n_mads=3.0)
        assert mask[-1]  # The 100.0 should be an outlier


class TestEstimateDoubletRate:
    def test_low_cell_count_has_floor(self):
        rate = estimate_doublet_rate(100)
        assert rate >= 0.01  # Floor at 1%

    def test_high_cell_count_has_cap(self):
        rate = estimate_doublet_rate(100000)
        assert rate <= 0.15  # Cap at 15%

    def test_typical_cell_count(self):
        rate = estimate_doublet_rate(5000)
        assert 0.01 <= rate <= 0.15
        # 5000 cells: 0.008 * 5 = 0.04
        assert abs(rate - 0.04) < 0.001
