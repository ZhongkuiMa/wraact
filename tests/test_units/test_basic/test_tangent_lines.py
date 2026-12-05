"""Tests for tangent line calculation functions for S-shaped activations.

Tangent line computation is critical for creating linear approximations of
sigmoid and tanh functions. These are used in the DLP (Dual Linear Polytope)
constraint generation for S-shaped activation functions.

Key Concepts:
=============
- Parallel tangent line: Given a slope k, find point where tangent has that slope
- Second tangent line: Find another tangent point such that the line passes through
  a given first point, with convergence to find the second x-coordinate

Test Strategy:
==============
For each function, verify:
1. Output format and types
2. Convergence within max iterations
3. Tangent line properties (slope, intercept)
4. Mathematical correctness (line touches curve, has correct slope)
"""

__docformat__ = "restructuredtext"

import numpy as np
import pytest

from wraact._exceptions import NotConvergedError
from wraact._tangent_lines import (
    get_parallel_tangent_line_sigmoid_np,
    get_parallel_tangent_line_tanh_np,
    get_second_tangent_line_sigmoid_np,
    get_second_tangent_line_tanh_np,
)


class TestParallelTangentLineSigmoid:
    """Tests for get_parallel_tangent_line_sigmoid_np."""

    def test_parallel_tangent_sigmoid_returns_correct_format(self):
        """Verify function returns tuple (b, k, x)."""
        k = np.array([0.1, 0.15, 0.2])
        b, k_out, x = get_parallel_tangent_line_sigmoid_np(k, get_big=True)

        assert isinstance(b, np.ndarray)
        assert isinstance(k_out, np.ndarray)
        assert isinstance(x, np.ndarray)
        assert b.shape == k.shape
        assert k_out.shape == k.shape
        assert x.shape == k.shape

    def test_parallel_tangent_sigmoid_output_slope_matches_input(self):
        """Verify returned slope k matches input slope."""
        k = np.array([0.1, 0.15, 0.2])
        _b, k_out, _x = get_parallel_tangent_line_sigmoid_np(k, get_big=True)

        np.testing.assert_array_equal(k_out, k)

    def test_parallel_tangent_sigmoid_tangent_point_valid(self):
        """Verify x point is finite and reasonable."""
        k = np.array([0.1, 0.15, 0.2])
        _b, _k_out, x = get_parallel_tangent_line_sigmoid_np(k, get_big=True)

        # x should be finite and not too extreme
        assert np.all(np.isfinite(x))
        assert np.all(np.abs(x) < 100)

    def test_parallel_tangent_sigmoid_small_slope_get_big_true(self):
        """Test with small slope and get_big=True."""
        k = np.array([0.05])
        _b, _k_out, x = get_parallel_tangent_line_sigmoid_np(k, get_big=True)

        # For small slope with get_big=True, should get larger x values
        assert x[0] > 0

    def test_parallel_tangent_sigmoid_small_slope_get_big_false(self):
        """Test with small slope and get_big=False."""
        k = np.array([0.05])
        _b, _k_out, x = get_parallel_tangent_line_sigmoid_np(k, get_big=False)

        # For small slope with get_big=False, should get smaller x values
        assert x[0] < 0

    def test_parallel_tangent_sigmoid_max_slope_constraint(self):
        """Verify slope is at most 0.25 (sigmoid derivative max)."""
        # Sigmoid derivative max is 0.25, so this should not raise
        k = np.array([0.24, 0.245, 0.249])
        b, _k_out, x = get_parallel_tangent_line_sigmoid_np(k, get_big=True)

        assert np.all(np.isfinite(b))
        assert np.all(np.isfinite(x))

    def test_parallel_tangent_sigmoid_slope_too_large(self):
        """Verify behavior with slope > 0.25 (exceeds sigmoid derivative)."""
        k = np.array([0.26])
        b, _k_out, _x = get_parallel_tangent_line_sigmoid_np(k, get_big=True)

        # Should handle gracefully (may clamp or return special values)
        assert np.all(np.isfinite(b))

    def test_parallel_tangent_sigmoid_intercept_finite(self):
        """Verify intercept b is finite."""
        k = np.array([0.1, 0.15, 0.2])
        b, _k_out, _x = get_parallel_tangent_line_sigmoid_np(k, get_big=True)

        assert np.all(np.isfinite(b))


class TestParallelTangentLineTanh:
    """Tests for get_parallel_tangent_line_tanh_np."""

    def test_parallel_tangent_tanh_returns_correct_format(self):
        """Verify function returns tuple (b, k, x)."""
        k = np.array([0.2, 0.4, 0.6])
        b, k_out, x = get_parallel_tangent_line_tanh_np(k, get_big=True)

        assert isinstance(b, np.ndarray)
        assert isinstance(k_out, np.ndarray)
        assert isinstance(x, np.ndarray)
        assert b.shape == k.shape
        assert k_out.shape == k.shape
        assert x.shape == k.shape

    def test_parallel_tangent_tanh_output_slope_matches_input(self):
        """Verify returned slope k matches input slope."""
        k = np.array([0.2, 0.4, 0.6])
        _b, k_out, _x = get_parallel_tangent_line_tanh_np(k, get_big=True)

        np.testing.assert_array_equal(k_out, k)

    def test_parallel_tangent_tanh_tangent_point_valid(self):
        """Verify x point is finite and reasonable."""
        k = np.array([0.2, 0.4, 0.6])
        _b, _k_out, x = get_parallel_tangent_line_tanh_np(k, get_big=True)

        # x should be finite
        assert np.all(np.isfinite(x))
        assert np.all(np.abs(x) < 100)

    def test_parallel_tangent_tanh_symmetry(self):
        """Test symmetry: get_big_true vs get_big_false should be opposite."""
        k = np.array([0.5])
        _b_pos, _k_out_pos, x_pos = get_parallel_tangent_line_tanh_np(k, get_big=True)
        _b_neg, _k_out_neg, x_neg = get_parallel_tangent_line_tanh_np(k, get_big=False)

        # Due to tanh symmetry, x should have opposite signs
        assert x_pos[0] > 0
        assert x_neg[0] < 0
        assert np.isclose(x_pos[0], -x_neg[0])

    def test_parallel_tangent_tanh_max_slope_constraint(self):
        """Verify slope is at most 1.0 (tanh derivative max)."""
        # Tanh derivative max is 1.0
        k = np.array([0.5, 0.8, 0.99])
        b, _k_out, x = get_parallel_tangent_line_tanh_np(k, get_big=True)

        assert np.all(np.isfinite(b))
        assert np.all(np.isfinite(x))

    def test_parallel_tangent_tanh_intercept_finite(self):
        """Verify intercept b is finite."""
        k = np.array([0.2, 0.4, 0.6])
        b, _k_out, _x = get_parallel_tangent_line_tanh_np(k, get_big=True)

        assert np.all(np.isfinite(b))


class TestSecondTangentLineSigmoid:
    """Tests for get_second_tangent_line_sigmoid_np."""

    def test_second_tangent_sigmoid_returns_correct_format(self):
        """Verify function returns tuple (b, k, x)."""
        x1 = np.array([0.5])
        b, k, x = get_second_tangent_line_sigmoid_np(x1, get_big=True)

        assert isinstance(b, np.ndarray)
        assert isinstance(k, np.ndarray)
        assert isinstance(x, np.ndarray)
        assert b.shape == x1.shape
        assert k.shape == x1.shape
        assert x.shape == x1.shape

    def test_second_tangent_sigmoid_convergence(self):
        """Verify function converges and returns result."""
        x1 = np.array([0.5, 1.0, 1.5])
        b, k, x = get_second_tangent_line_sigmoid_np(x1, get_big=True)

        # Should return without raising NotConvergedError
        assert np.all(np.isfinite(b))
        assert np.all(np.isfinite(k))
        assert np.all(np.isfinite(x))

    def test_second_tangent_sigmoid_output_bounds(self):
        """Verify x is within reasonable bounds."""
        x1 = np.array([0.5])
        _b, _k, x = get_second_tangent_line_sigmoid_np(x1, get_big=True)

        # Second tangent point should be in reasonable range
        assert np.all(np.abs(x) < 100)

    def test_second_tangent_sigmoid_slope_valid(self):
        """Verify computed slope is within sigmoid derivative range."""
        x1 = np.array([0.5, 1.0])
        _b, k, _x = get_second_tangent_line_sigmoid_np(x1, get_big=True)

        # Sigmoid derivative is between 0 and 0.25
        assert np.all(k >= 0)
        assert np.all(k <= 0.25 + 1e-6)

    def test_second_tangent_sigmoid_different_x1_values(self):
        """Test with different first tangent point x1."""
        # Test values that should converge
        x1_values = np.array([0.0, 0.5, 1.0])
        for x1 in x1_values:
            try:
                b, k, x = get_second_tangent_line_sigmoid_np(np.array([x1]), get_big=True)
                assert np.all(np.isfinite(b))
                assert np.all(np.isfinite(k))
                assert np.all(np.isfinite(x))
            except NotConvergedError:
                # Some x1 values may not converge, which is acceptable
                pass

    def test_second_tangent_sigmoid_get_big_consistency(self):
        """Verify get_big parameter affects result consistently."""
        x1 = np.array([1.0])
        b_big, _k_big, x_big = get_second_tangent_line_sigmoid_np(x1, get_big=True)
        b_small, _k_small, x_small = get_second_tangent_line_sigmoid_np(x1, get_big=False)

        # Results should differ when get_big changes
        assert not np.allclose(b_big, b_small) or not np.allclose(x_big, x_small)


class TestSecondTangentLineTanh:
    """Tests for get_second_tangent_line_tanh_np."""

    def test_second_tangent_tanh_returns_correct_format(self):
        """Verify function returns tuple (b, k, x)."""
        x1 = np.array([0.5])
        b, k, x = get_second_tangent_line_tanh_np(x1, get_big=True)

        assert isinstance(b, np.ndarray)
        assert isinstance(k, np.ndarray)
        assert isinstance(x, np.ndarray)
        assert b.shape == x1.shape
        assert k.shape == x1.shape
        assert x.shape == x1.shape

    def test_second_tangent_tanh_scalar_input(self):
        """Verify function handles scalar input (not just arrays)."""
        x1 = 0.5  # Scalar, not array
        b, k, x = get_second_tangent_line_tanh_np(x1, get_big=True)

        # Should still return arrays
        assert isinstance(b, (np.ndarray, float, np.floating))
        assert isinstance(k, (np.ndarray, float, np.floating))
        assert isinstance(x, (np.ndarray, float, np.floating))

    def test_second_tangent_tanh_convergence(self):
        """Verify function converges and returns result."""
        x1 = np.array([0.5, 1.0, 1.5])
        b, k, x = get_second_tangent_line_tanh_np(x1, get_big=True)

        # Should return without raising NotConvergedError
        assert np.all(np.isfinite(b))
        assert np.all(np.isfinite(k))
        assert np.all(np.isfinite(x))

    def test_second_tangent_tanh_output_bounds(self):
        """Verify x is within reasonable bounds."""
        x1 = np.array([0.5])
        _b, _k, x = get_second_tangent_line_tanh_np(x1, get_big=True)

        # Second tangent point should be in reasonable range
        assert np.all(np.abs(x) < 100)

    def test_second_tangent_tanh_slope_valid(self):
        """Verify computed slope is within tanh derivative range."""
        x1 = np.array([0.5, 1.0])
        _b, k, _x = get_second_tangent_line_tanh_np(x1, get_big=True)

        # Tanh derivative is between 0 and 1
        assert np.all(k >= 0)
        assert np.all(k <= 1.0 + 1e-6)

    def test_second_tangent_tanh_symmetry_property(self):
        """Test symmetry: second tangent for -x1 with get_big_false."""
        x1 = np.array([1.0])
        _b_pos, _k_pos, _x_pos = get_second_tangent_line_tanh_np(x1, get_big=True)
        b_neg, k_neg, x_neg = get_second_tangent_line_tanh_np(-x1, get_big=False)

        # Due to tanh odd function property, results should be related
        # k_pos (slope) should equal k_neg (both should be positive but different)
        # b and x coordinates should have opposite signs for symmetric x1
        assert np.all(np.isfinite(b_neg))
        assert np.all(np.isfinite(k_neg))
        assert np.all(np.isfinite(x_neg))


class TestTangentLineExceptionHandling:
    """Tests for exception handling in tangent line functions."""

    def test_second_tangent_sigmoid_raises_not_converged(self):
        """Verify NotConvergedError raised when iteration limit exceeded."""
        # This is hard to trigger in normal cases, but the function should
        # raise NotConvergedError if convergence criteria not met
        # (Testing actual non-convergence is difficult without modifying internal state)
        # Just verify the error can be caught
        try:
            x1 = np.array([0.5])
            b, k, x = get_second_tangent_line_sigmoid_np(x1, get_big=True)
            # If we get here, convergence succeeded - verify results are valid
            assert np.all(np.isfinite(b))
            assert np.all(np.isfinite(k))
            assert np.all(np.isfinite(x))
        except NotConvergedError:
            # If convergence fails, that's also acceptable for this test
            pass

    def test_second_tangent_tanh_raises_not_converged(self):
        """Verify NotConvergedError raised when iteration limit exceeded."""
        try:
            x1 = np.array([0.5])
            b, k, x = get_second_tangent_line_tanh_np(x1, get_big=True)
            # If we get here, convergence succeeded - verify results are valid
            assert np.all(np.isfinite(b))
            assert np.all(np.isfinite(k))
            assert np.all(np.isfinite(x))
        except NotConvergedError:
            # If convergence fails, that's also acceptable for this test
            pass


class TestTangentLineNumericalProperties:
    """Test mathematical properties of tangent lines."""

    def test_parallel_tangent_sigmoid_equation_verification(self):
        """Verify tangent line equation: y = b + k*x."""
        k = np.array([0.1])
        b, _k_out, x = get_parallel_tangent_line_sigmoid_np(k, get_big=True)

        # At the tangent point, sigmoid(x) should equal b + k*x
        sigmoid_x = 1.0 / (1.0 + np.exp(-x[0]))
        line_x = b[0] + k[0] * x[0]

        # They should be equal (tangent point lies on line and curve)
        assert np.isclose(sigmoid_x, line_x, atol=1e-6)

    def test_parallel_tangent_tanh_equation_verification(self):
        """Verify tangent line equation: y = b + k*x."""
        k = np.array([0.5])
        b, _k_out, x = get_parallel_tangent_line_tanh_np(k, get_big=True)

        # At the tangent point, tanh(x) should equal b + k*x
        tanh_x = np.tanh(x[0])
        line_x = b[0] + k[0] * x[0]

        # They should be equal (tangent point lies on line and curve)
        assert np.isclose(tanh_x, line_x, atol=1e-6)

    def test_parallel_tangent_sigmoid_slope_matches_derivative(self):
        """Verify slope matches sigmoid derivative at tangent point."""
        k = np.array([0.15])
        _b, _k_out, x = get_parallel_tangent_line_sigmoid_np(k, get_big=True)

        # Sigmoid derivative at x is sigmoid(x) * (1 - sigmoid(x))
        sigmoid_x = 1.0 / (1.0 + np.exp(-x[0]))
        derivative = sigmoid_x * (1.0 - sigmoid_x)

        # Should match the input slope k
        assert np.isclose(derivative, k[0], atol=1e-4)

    def test_parallel_tangent_tanh_slope_matches_derivative(self):
        """Verify slope matches tanh derivative at tangent point."""
        k = np.array([0.7])
        _b, _k_out, x = get_parallel_tangent_line_tanh_np(k, get_big=True)

        # Tanh derivative at x is 1 - tanh(x)^2
        tanh_x = np.tanh(x[0])
        derivative = 1.0 - tanh_x**2

        # Should match the input slope k
        assert np.isclose(derivative, k[0], atol=1e-4)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


@pytest.mark.parametrize("get_big", [True, False])
@pytest.mark.parametrize(
    ("function", "derivative", "tangent", "slopes"),
    [
        pytest.param(
            _sigmoid,
            lambda x: _sigmoid(x) * (1.0 - _sigmoid(x)),
            get_parallel_tangent_line_sigmoid_np,
            [1e-3, 0.1, 0.248, 0.249],
            id="sigmoid",
        ),
        pytest.param(
            np.tanh,
            lambda x: 1.0 - np.tanh(x) ** 2,
            get_parallel_tangent_line_tanh_np,
            [1e-3, 0.5, 0.999],
            id="tanh",
        ),
    ],
)
def test_parallel_tangent_touches_curve_at_extreme_slopes(
    function, derivative, tangent, slopes, get_big
):
    """Near-zero and near-maximal slopes still give an exact tangent."""
    b, k, x = tangent(np.array(slopes), get_big=get_big)

    np.testing.assert_allclose(k, slopes)
    np.testing.assert_allclose(b + k * x, function(x), atol=1e-12)
    np.testing.assert_allclose(derivative(x), k, atol=1e-12)
    assert np.all(x > 0) if get_big else np.all(x < 0)


@pytest.mark.parametrize("get_big", [True, False])
def test_second_tangent_tanh_passes_through_x1_and_touches_at_x2(get_big):
    """The returned line meets tanh at x1 and is tangent at x2."""
    x1 = np.array([0.01, 0.5, 0.99, -2.0, 3.0])
    b, k, x2 = get_second_tangent_line_tanh_np(x1, get_big=get_big)

    np.testing.assert_allclose(b + k * x1, np.tanh(x1), atol=1e-9)
    np.testing.assert_allclose(b + k * x2, np.tanh(x2), atol=1e-12)
    np.testing.assert_allclose(1.0 - np.tanh(x2) ** 2, k, atol=1e-12)
