"""Numeric tests for cadence, symmetry, and stride bookkeeping."""

import numpy as np

from pose2kinematics.metrics import cadence_spm, symmetry_index


def test_cadence_from_stride_time():
    # A 1.0 s stride is two steps, so 120 steps/min.
    np.testing.assert_allclose(cadence_spm(1.0), 120.0)
    np.testing.assert_allclose(cadence_spm(0.8), 150.0)
    assert np.isnan(cadence_spm(0.0))


def test_robinson_symmetry_index():
    np.testing.assert_allclose(symmetry_index(1.0, 1.0), 0.0)
    # 10% SI: |1.05 - 0.95| / 1.00 * 100 = 10
    np.testing.assert_allclose(symmetry_index(1.05, 0.95), 10.0)
    assert np.isnan(symmetry_index(0.0, 0.0))
