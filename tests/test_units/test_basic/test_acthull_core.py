"""Core ActHull tests targeting remaining coverage gaps.

This module tests core ActHull functionality and edge cases:
1. Bounds validation and input constraints
2. High-dimensional polytopes
3. Mixed mode configurations
4. Degenerate and edge case polytopes
5. Output shapes and dimensions
"""

__docformat__ = "restructuredtext"

from unittest.mock import patch

import numpy as np
import pytest

from wraact._acthull import ActHull


def test_numeric_failure_does_not_write_caller_data() -> None:
    """Failure reporting must remain side-effect free by default."""
    with (
        patch("pathlib.Path.open", side_effect=AssertionError("unexpected diagnostic write")),
        pytest.raises(RuntimeError, match="failed after numeric fallback"),
    ):
        ActHull._record_and_raise_exception(ValueError("invalid polytope"))


class TestActHullBoundsHandling:
    """Test bounds validation and handling in ActHull."""

    def test_relu_large_dimension_bounds(self, relu_hull_class):
        """Test ReLU with large dimensional input bounds."""
        hull = relu_hull_class()
        d = 10
        lb = -np.ones(d)
        ub = np.ones(d)

        constraints = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)

        assert constraints.shape[1] == 2 * d + 1  # 2d + 1
        assert np.all(np.isfinite(constraints))

    def test_leakyrelu_asymmetric_large_bounds(self, leakyrelu_hull_class):
        """Test LeakyReLU with large asymmetric bounds."""
        hull = leakyrelu_hull_class()
        lb = np.array([-100.0, -50.0, -200.0])
        ub = np.array([50.0, 100.0, 10.0])

        constraints = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)

        assert isinstance(constraints, np.ndarray)
        assert np.all(np.isfinite(constraints))

    def test_elu_both_constraint_modes_with_different_bounds(self, elu_hull_class):
        """Test ELU with both modes and varying bound configurations."""
        hull = elu_hull_class(if_cal_single_neuron_constrs=True, if_cal_multi_neuron_constrs=True)

        # Test with different bound configurations
        test_cases = [
            (np.array([-1.0, -1.0]), np.array([1.0, 1.0])),  # Symmetric
            (np.array([-2.0, -1.0]), np.array([0.5, 2.0])),  # Asymmetric
            (np.array([-5.0, -5.0]), np.array([5.0, 5.0])),  # Large bounds
        ]

        for lb, ub in test_cases:
            constraints = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
            assert np.all(np.isfinite(constraints))


class TestActHullMultiDimensional:
    """Test ActHull with various dimensionalities."""

    def test_sigmoid_very_high_dimension(self, sigmoid_hull_class):
        """Test Sigmoid with high-dimensional input."""
        hull = sigmoid_hull_class()
        d = 8
        lb = -2.0 * np.ones(d)
        ub = 2.0 * np.ones(d)

        constraints = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)

        assert isinstance(constraints, np.ndarray)
        assert np.all(np.isfinite(constraints))

    def test_tanh_high_dimension(self, tanh_hull_class):
        """Test Tanh with high-dimensional input."""
        hull = tanh_hull_class()
        d = 6
        lb = -2.0 * np.ones(d)
        ub = 2.0 * np.ones(d)

        constraints = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)

        assert isinstance(constraints, np.ndarray)
        assert np.all(np.isfinite(constraints))

    def test_maxpool_high_dimension(self, maxpool_hull_class):
        """Test MaxPool with high-dimensional input."""
        hull = maxpool_hull_class()
        d = 7
        lb = -np.ones(d)
        ub = np.ones(d)

        constraints = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)

        assert constraints.shape[1] == d + 2  # d+2 for maxpool
        assert np.all(np.isfinite(constraints))


class TestActHullOutputDimensions:
    """Test output dimensions for different configurations."""

    def test_relu_single_neuron_output_dims(self, relu_hull_class):
        """Test ReLU single-neuron output dimensions across various input sizes."""
        for d in range(1, 8):
            lb = -np.ones(d)
            ub = np.ones(d)

            hull = relu_hull_class(
                if_cal_single_neuron_constrs=True, if_cal_multi_neuron_constrs=False
            )
            constraints = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)

            assert constraints.shape[1] == 2 * d + 1

    def test_maxpool_output_dims_various_inputs(self, maxpool_hull_class):
        """Test MaxPool output dimensions across various input sizes."""
        for d in range(2, 9):
            lb = -np.ones(d)
            ub = np.ones(d)

            hull = maxpool_hull_class()
            constraints = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)

            assert constraints.shape[1] == d + 2  # d+2 format for maxpool

    def test_sigmoid_output_dims(self, sigmoid_hull_class):
        """Test Sigmoid output dimensions."""
        for d in range(1, 7):
            lb = -2.0 * np.ones(d)
            ub = 2.0 * np.ones(d)

            hull = sigmoid_hull_class()
            constraints = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)

            assert constraints.shape[1] == 2 * d + 1


class TestActHullSpecialBounds:
    """Test ActHull with special bound configurations."""

    def test_relu_near_zero_bounds(self, relu_hull_class):
        """Test ReLU with bounds very close to zero."""
        hull = relu_hull_class()
        lb = np.array([-0.1, -0.1])
        ub = np.array([0.1, 0.1])

        constraints = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)

        assert isinstance(constraints, np.ndarray)
        assert np.all(np.isfinite(constraints))

    def test_leakyrelu_crossing_zero_asymmetric(self, leakyrelu_hull_class):
        """Test LeakyReLU with asymmetric bounds crossing zero."""
        hull = leakyrelu_hull_class()
        lb = np.array([-10.0, -0.5, -2.0])
        ub = np.array([-0.1, 10.0, 0.1])

        constraints = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)

        assert isinstance(constraints, np.ndarray)
        assert np.all(np.isfinite(constraints))

    def test_elu_crossing_zero(self, elu_hull_class):
        """Test ELU with bounds crossing zero."""
        hull = elu_hull_class()
        lb = np.array([-3.0, -1.0, -0.5])
        ub = np.array([0.5, 2.0, 3.0])

        constraints = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)

        assert isinstance(constraints, np.ndarray)
        assert np.all(np.isfinite(constraints))

    def test_sigmoid_extreme_bounds(self, sigmoid_hull_class):
        """Test Sigmoid with extreme bounds."""
        hull = sigmoid_hull_class()
        lb = np.array([-10.0, -5.0])
        ub = np.array([5.0, 10.0])

        constraints = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)

        assert isinstance(constraints, np.ndarray)
        assert np.all(np.isfinite(constraints))


class TestActHullReproducibility:
    """Test reproducibility of ActHull computations."""

    def test_relu_multi_call_reproducibility(self, relu_hull_class):
        """Test ReLU produces identical results across multiple calls."""
        hull = relu_hull_class()
        lb = np.array([-2.0, -2.0, -2.0])
        ub = np.array([2.0, 2.0, 2.0])

        results = []
        for _ in range(5):
            constraints = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
            results.append(constraints)

        # All should be identical
        for i in range(1, len(results)):
            np.testing.assert_array_equal(results[0], results[i])

    def test_leakyrelu_multi_call_reproducibility(self, leakyrelu_hull_class):
        """Test LeakyReLU reproducibility."""
        hull = leakyrelu_hull_class(
            if_cal_single_neuron_constrs=True, if_cal_multi_neuron_constrs=True
        )
        lb = np.array([-1.0, -1.0])
        ub = np.array([1.0, 1.0])

        results = []
        for _ in range(3):
            constraints = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
            results.append(constraints)

        # All should be identical
        for i in range(1, len(results)):
            np.testing.assert_array_equal(results[0], results[i])

    def test_tanh_multi_call_reproducibility(self, tanh_hull_class):
        """Test Tanh reproducibility."""
        hull = tanh_hull_class()
        lb = np.array([-2.0, -2.0])
        ub = np.array([2.0, 2.0])

        results = []
        for _ in range(3):
            constraints = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
            results.append(constraints)

        for i in range(1, len(results)):
            np.testing.assert_array_equal(results[0], results[i])


def _fail_on_float(original):
    """Wrap a CDD call so the float attempt fails and the fraction retry runs."""

    def wrapped(*args, **kwargs):
        dtype = kwargs.get("dtype_cdd", args[-1] if args else None)
        if dtype == "float":
            raise ArithmeticError("forced float failure")
        return original(*args, **kwargs)

    return wrapped


@pytest.mark.parametrize("method", ["cal_vertices", "cal_constrs"])
def test_float_failure_retries_in_fraction_without_debug(method, monkeypatch) -> None:
    """Outside DEBUG a float CDD failure falls back to exact arithmetic."""
    from wraact import ReLUHull
    from wraact._acthull import _act

    hull = ReLUHull()
    monkeypatch.setattr(_act, "DEBUG", False)
    monkeypatch.setattr(hull, method, _fail_on_float(getattr(hull, method)))

    constraints = hull.cal_hull(input_lower_bounds=-np.ones(2), input_upper_bounds=np.ones(2))

    assert np.all(np.isfinite(constraints))


@pytest.mark.parametrize("method", ["cal_vertices", "cal_constrs"])
def test_debug_propagates_the_float_failure(method, monkeypatch) -> None:
    """DEBUG disables the fraction retry so the original error surfaces."""
    from wraact import ReLUHull
    from wraact._acthull import _act

    hull = ReLUHull()
    monkeypatch.setattr(_act, "DEBUG", True)
    monkeypatch.setattr(hull, method, _fail_on_float(getattr(hull, method)))

    with pytest.raises(ArithmeticError, match="forced float failure"):
        hull.cal_hull(input_lower_bounds=-np.ones(2), input_upper_bounds=np.ones(2))


def test_combined_mode_keeps_rows_of_both_constraint_kinds(relu_hull_class) -> None:
    """Single + multi-neuron mode returns at least as many rows as either alone."""
    lb, ub = -np.ones(3), np.ones(3)

    def rows(*, single, multi):
        hull = relu_hull_class(
            if_cal_single_neuron_constrs=single, if_cal_multi_neuron_constrs=multi
        )
        return hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub).shape[0]

    both = rows(single=True, multi=True)
    assert both >= rows(single=True, multi=False)
    assert both >= rows(single=False, multi=True)
