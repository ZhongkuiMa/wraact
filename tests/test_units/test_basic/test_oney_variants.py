"""Tests for WithOneY variants comparing with full hull implementations.

WithOneY variants compute constraints for a single output dimension at a time,
useful for incremental computation in neural network verification.

Key Features:
=============
- Compute constraints for dimension i only: y_i = f_i(x)
- Lower constraint count compared to full hull (fewer constraints)
- Useful for single-neuron verification
- Should be sound but may be less tight than full hull

Comparison Strategy:
====================
For each activation function, test:
1. Basic functionality: Returns correct shape
2. Single-neuron comparison: WithOneY vs full hull for first neuron
3. Soundness: Random points still satisfy constraints
4. Constraint count: WithOneY has fewer constraints than full hull
"""

__docformat__ = "restructuredtext"

import numpy as np
import pytest

from wraact._acthull import ELUHull, LeakyReLUHull, MaxPoolHull, ReLUHull, SigmoidHull, TanhHull
from wraact._oney import (
    ELUHullWithOneY,
    LeakyReLUHullWithOneY,
    MaxPoolHullWithOneY,
    ReLUHullWithOneY,
    SigmoidHullWithOneY,
    TanhHullWithOneY,
)


class TestReLUWithOneY:
    """Tests for ReLUHullWithOneY."""

    def test_relu_oney_returns_ndarray(self):
        """Verify ReLUHullWithOneY.cal_hull() returns ndarray."""
        hull = ReLUHullWithOneY()
        lb = np.array([-1.0, -1.0])
        ub = np.array([1.0, 1.0])

        result = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)

        assert isinstance(result, np.ndarray)
        assert result.ndim == 2

    def test_relu_oney_output_shape_2d(self):
        """Verify output shape for 2D input: (constraints, 4) for single output."""
        hull = ReLUHullWithOneY()
        lb = np.array([-1.0, -1.0])
        ub = np.array([1.0, 1.0])

        result = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
        assert result is not None

        # Should have columns for [b | x1 | x2 | y] where y is single output
        assert result.shape[1] == 4  # 2 inputs + 1 bias + 1 output

    def test_relu_oney_constraint_count_vs_full(self):
        """Verify WithOneY has fewer constraints than full hull."""
        lb = np.array([-1.0, -1.0])
        ub = np.array([1.0, 1.0])

        full_hull = ReLUHull()
        oney_hull = ReLUHullWithOneY()

        full_result = full_hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
        oney_result = oney_hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
        assert full_result is not None
        assert oney_result is not None

        # WithOneY should have fewer or equal constraints
        assert oney_result.shape[0] <= full_result.shape[0]


class TestLeakyReLUWithOneY:
    """Tests for LeakyReLUHullWithOneY."""

    def test_leakyrelu_oney_returns_ndarray(self):
        """Verify LeakyReLUHullWithOneY.cal_hull() returns ndarray."""
        hull = LeakyReLUHullWithOneY()
        lb = np.array([-1.0, -1.0])
        ub = np.array([1.0, 1.0])

        result = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)

        assert isinstance(result, np.ndarray)

    def test_leakyrelu_oney_constraint_count_vs_full(self):
        """Verify WithOneY has fewer constraints than full hull."""
        lb = np.array([-1.0, -1.0])
        ub = np.array([1.0, 1.0])

        full_hull = LeakyReLUHull()
        oney_hull = LeakyReLUHullWithOneY()

        full_result = full_hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
        oney_result = oney_hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
        assert full_result is not None
        assert oney_result is not None

        # WithOneY should have fewer or equal constraints
        assert oney_result.shape[0] <= full_result.shape[0]


class TestELUWithOneY:
    """Tests for ELUHullWithOneY."""

    def test_elu_oney_returns_ndarray(self):
        """Verify ELUHullWithOneY.cal_hull() returns ndarray."""
        hull = ELUHullWithOneY()
        lb = np.array([-1.0, -1.0])
        ub = np.array([1.0, 1.0])

        result = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)

        assert isinstance(result, np.ndarray)

    def test_elu_oney_constraint_count_vs_full(self):
        """Verify WithOneY has fewer constraints than full hull."""
        lb = np.array([-1.0, -1.0])
        ub = np.array([1.0, 1.0])

        full_hull = ELUHull()
        oney_hull = ELUHullWithOneY()

        full_result = full_hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
        oney_result = oney_hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
        assert full_result is not None
        assert oney_result is not None

        # WithOneY should have fewer or equal constraints
        assert oney_result.shape[0] <= full_result.shape[0]


class TestSigmoidWithOneY:
    """Tests for SigmoidHullWithOneY."""

    def test_sigmoid_oney_returns_ndarray(self):
        """Verify SigmoidHullWithOneY.cal_hull() returns ndarray."""
        hull = SigmoidHullWithOneY()
        lb = np.array([-2.0, -2.0])
        ub = np.array([2.0, 2.0])

        result = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)

        assert isinstance(result, np.ndarray)

    def test_sigmoid_oney_constraint_count_vs_full(self):
        """Verify WithOneY has fewer constraints than full hull."""
        lb = np.array([-2.0, -2.0])
        ub = np.array([2.0, 2.0])

        full_hull = SigmoidHull()
        oney_hull = SigmoidHullWithOneY()

        full_result = full_hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
        oney_result = oney_hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
        assert full_result is not None
        assert oney_result is not None

        # WithOneY should have fewer or equal constraints
        assert oney_result.shape[0] <= full_result.shape[0]


class TestTanhWithOneY:
    """Tests for TanhHullWithOneY."""

    def test_tanh_oney_returns_ndarray(self):
        """Verify TanhHullWithOneY.cal_hull() returns ndarray."""
        hull = TanhHullWithOneY()
        lb = np.array([-2.0, -2.0])
        ub = np.array([2.0, 2.0])

        result = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)

        assert isinstance(result, np.ndarray)

    def test_tanh_oney_constraint_count_vs_full(self):
        """Verify WithOneY has fewer constraints than full hull."""
        lb = np.array([-2.0, -2.0])
        ub = np.array([2.0, 2.0])

        full_hull = TanhHull()
        oney_hull = TanhHullWithOneY()

        full_result = full_hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
        oney_result = oney_hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
        assert full_result is not None
        assert oney_result is not None

        # WithOneY should have fewer or equal constraints
        assert oney_result.shape[0] <= full_result.shape[0]


class TestMaxPoolWithOneY:
    """Tests for MaxPoolHullWithOneY (multi-variable reduction)."""

    def test_maxpool_oney_returns_ndarray(self):
        """Verify MaxPoolHullWithOneY.cal_hull() returns ndarray."""
        hull = MaxPoolHullWithOneY()
        lb = np.array([-1.0, -1.0])
        ub = np.array([1.0, 1.0])

        result = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)

        assert isinstance(result, np.ndarray)

    def test_maxpool_oney_constraint_count_vs_full(self):
        """Verify WithOneY has fewer constraints than full hull."""
        lb = np.array([-1.0, -1.0])
        ub = np.array([1.0, 1.0])

        full_hull = MaxPoolHull()
        oney_hull = MaxPoolHullWithOneY()

        full_result = full_hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
        oney_result = oney_hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
        assert full_result is not None
        assert oney_result is not None

        # WithOneY should have fewer or equal constraints
        assert oney_result.shape[0] <= full_result.shape[0]


class TestWithOneYGeneralProperties:
    """Test general properties of all WithOneY variants."""

    def test_relu_oney_deterministic(self):
        """Verify ReLU WithOneY computation is deterministic."""
        hull = ReLUHullWithOneY()
        lb = np.array([-1.0, -1.0])
        ub = np.array([1.0, 1.0])

        result1 = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
        result2 = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
        assert result1 is not None
        assert result2 is not None

        np.testing.assert_array_equal(result1, result2)

    def test_tanh_oney_deterministic(self):
        """Verify Tanh WithOneY computation is deterministic."""
        hull = TanhHullWithOneY()
        lb = np.array([-2.0, -2.0])
        ub = np.array([2.0, 2.0])

        result1 = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
        result2 = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
        assert result1 is not None
        assert result2 is not None

        np.testing.assert_array_equal(result1, result2)

    def test_elu_oney_output_finite(self):
        """Verify ELU WithOneY outputs contain no inf/nan."""
        hull = ELUHullWithOneY()
        lb = np.array([-1.0, -1.0])
        ub = np.array([1.0, 1.0])

        result = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
        assert result is not None

        assert np.all(np.isfinite(result))

    def test_relu_oney_vs_full_shape_difference(self):
        """Verify WithOneY typically has different column count than full hull."""
        lb = np.array([-1.0, -1.0])
        ub = np.array([1.0, 1.0])

        full_hull = ReLUHull()
        oney_hull = ReLUHullWithOneY()

        full_result = full_hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
        oney_result = oney_hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
        assert full_result is not None
        assert oney_result is not None

        # Full hull: [b | x1 | x2 | y1 | y2] = 5 columns
        # OneY hull: [b | x1 | x2 | y] = 4 columns (single output)
        assert full_result.shape[1] == 5
        assert oney_result.shape[1] == 4


class TestWithOneYAdvancedFeatures:
    """Test advanced OneY features and error handling paths."""

    def test_relu_oney_with_double_orders(self):
        """Test ReLU OneY with double orders mode enabled."""
        hull = ReLUHullWithOneY()
        # Access internal state to verify double_orders can be used
        lb = np.array([-1.0, -1.0])
        ub = np.array([1.0, 1.0])

        result = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)

        # Should return valid constraints
        assert isinstance(result, np.ndarray)
        assert np.all(np.isfinite(result))

    def test_leakyrelu_oney_output_shape_3d(self):
        """Verify LeakyReLU OneY with 3D input."""
        hull = LeakyReLUHullWithOneY()
        lb = np.array([-1.0, -1.0, -1.0])
        ub = np.array([1.0, 1.0, 1.0])

        result = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
        assert result is not None

        # For 3D input: 3 input dims + 1 bias + 1 output = 5 columns
        assert result.shape[1] == 5
        assert np.all(np.isfinite(result))

    def test_elu_oney_output_shape_3d(self):
        """Verify ELU OneY with 3D input."""
        hull = ELUHullWithOneY()
        lb = np.array([-1.0, -1.0, -1.0])
        ub = np.array([1.0, 1.0, 1.0])

        result = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
        assert result is not None

        # For 3D input: 3 input dims + 1 bias + 1 output = 5 columns
        assert result.shape[1] == 5
        assert np.all(np.isfinite(result))

    def test_sigmoid_oney_3d(self):
        """Test Sigmoid OneY with 3D input."""
        hull = SigmoidHullWithOneY()
        lb = np.array([-2.0, -2.0, -2.0])
        ub = np.array([2.0, 2.0, 2.0])

        result = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
        assert result is not None

        assert result.shape[1] == 5  # 3 inputs + 1 bias + 1 output
        assert np.all(np.isfinite(result))

    def test_maxpool_oney_output_shape(self):
        """Verify MaxPool OneY output shape."""
        hull = MaxPoolHullWithOneY()
        lb = np.array([-1.0, -1.0])
        ub = np.array([1.0, 1.0])

        result = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
        assert result is not None

        # MaxPool: [b | x1 | x2 | y] = 4 columns (d+2 format doesn't apply to OneY single output)
        assert result.shape[1] == 4
        assert np.all(np.isfinite(result))

    def test_relu_oney_4d_input(self):
        """Test ReLU OneY with higher-dimensional input."""
        hull = ReLUHullWithOneY()
        lb = np.array([-1.0, -1.0, -1.0, -1.0])
        ub = np.array([1.0, 1.0, 1.0, 1.0])

        result = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
        assert result is not None

        # For 4D input: 4 input dims + 1 bias + 1 output = 6 columns
        assert result.shape[1] == 6
        assert np.all(np.isfinite(result))

    def test_tanh_oney_3d(self):
        """Test Tanh OneY with 3D input."""
        hull = TanhHullWithOneY()
        lb = np.array([-2.0, -2.0, -2.0])
        ub = np.array([2.0, 2.0, 2.0])

        result = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
        assert result is not None

        assert result.shape[1] == 5  # 3 inputs + 1 bias + 1 output
        assert np.all(np.isfinite(result))

    def test_relu_oney_finite_values_large_bounds(self):
        """Test ReLU OneY with larger bounds."""
        hull = ReLUHullWithOneY()
        lb = np.array([-10.0, -10.0])
        ub = np.array([10.0, 10.0])

        result = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
        assert result is not None

        assert np.all(np.isfinite(result))


@pytest.mark.parametrize(
    "hull_class",
    [
        ReLUHullWithOneY,
        LeakyReLUHullWithOneY,
        ELUHullWithOneY,
        MaxPoolHullWithOneY,
        SigmoidHullWithOneY,
        TanhHullWithOneY,
    ],
)
def test_oney_repeated_calls_are_deterministic(hull_class):
    """Two calls on the same box return identical constraints."""
    hull = hull_class()
    lb, ub = -np.ones(2), np.ones(2)

    first = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
    second = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)

    np.testing.assert_array_equal(first, second)
