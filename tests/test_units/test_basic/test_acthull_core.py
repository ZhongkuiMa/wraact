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
        ActHull._record_and_raise_exception(
            ValueError("invalid polytope"),
            np.array([[1.0, 2.0]]),
            np.array([[1.0, 0.0]]),
            np.array([0.0]),
            np.array([1.0]),
        )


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


class TestActHullConstraintCombinations:
    """Test various constraint mode combinations."""

    def test_relu_single_multi_combined_soundness(self, relu_hull_class):
        """Test ReLU with combined single and multi-neuron modes."""

        def relu_np(x):
            return np.maximum(0, x)

        lb = np.array([-2.0, -2.0, -2.0])
        ub = np.array([2.0, 2.0, 2.0])

        hull = relu_hull_class(if_cal_single_neuron_constrs=True, if_cal_multi_neuron_constrs=True)
        constraints = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)

        # Soundness check
        num_samples = 300
        rng = np.random.default_rng(123)
        samples = rng.uniform(lb, ub, (num_samples, 3))

        violations = 0
        for x in samples:
            y = relu_np(x)
            point = np.concatenate([x, y])

            b = constraints[:, 0]
            a = constraints[:, 1:]
            constraint_values = b + a @ point

            if not np.all(constraint_values >= -1e-6):
                violations += 1

        satisfaction_rate = 100.0 * (num_samples - violations) / num_samples
        assert satisfaction_rate >= 99.0

    def test_leakyrelu_combined_modes_3d_soundness(self, leakyrelu_hull_class):
        """Test LeakyReLU soundness with combined constraint modes in 3D."""

        def leakyrelu_np(x, negative_slope=0.01):
            return np.where(x >= 0, x, negative_slope * x)

        lb = np.array([-1.5, -1.5, -1.5])
        ub = np.array([1.5, 1.5, 1.5])

        hull = leakyrelu_hull_class(
            if_cal_single_neuron_constrs=True, if_cal_multi_neuron_constrs=True
        )
        constraints = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)

        num_samples = 300
        rng = np.random.default_rng(456)
        samples = rng.uniform(lb, ub, (num_samples, 3))

        violations = 0
        for x in samples:
            y = leakyrelu_np(x)
            point = np.concatenate([x, y])

            b = constraints[:, 0]
            a = constraints[:, 1:]
            constraint_values = b + a @ point

            if not np.all(constraint_values >= -1e-6):
                violations += 1

        satisfaction_rate = 100.0 * (num_samples - violations) / num_samples
        assert satisfaction_rate >= 95.0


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
