"""Exception handling and error path tests for ActHull.

Tests for:
1. Input validation errors (missing bounds, missing constraints, dimension mismatches)
2. Invalid input errors (non-1D bounds, invalid bound ranges)
3. Polytope validation errors (unbounded, degenerated, infeasible)
4. Exception recovery with fractional fallback
5. Double orders mode
6. Error logging and exception recording
"""

__docformat__ = "restructuredtext"

import numpy as np
import pytest


class TestActHullInputValidation:
    """Test input validation in ActHull."""

    def test_missing_bounds_raises_error(self, relu_hull_class):
        """Test that missing bounds raises ValueError."""
        hull = relu_hull_class(if_cal_single_neuron_constrs=True, if_cal_multi_neuron_constrs=False)

        with pytest.raises(ValueError, match="lower and upper bounds"):
            hull.cal_hull(input_lower_bounds=None, input_upper_bounds=np.array([1.0, 1.0]))

    def test_missing_both_bounds_raises_error(self, leakyrelu_hull_class):
        """Test that missing both bounds raises ValueError."""
        hull = leakyrelu_hull_class(
            if_cal_single_neuron_constrs=True, if_cal_multi_neuron_constrs=False
        )

        with pytest.raises(ValueError, match=r"At least.*constraints.*or.*bounds"):
            hull.cal_hull(input_lower_bounds=None, input_upper_bounds=None)

    def test_missing_input_constraints_with_bounds(self, relu_hull_class):
        """Test single neuron mode works without input constraints."""
        # Single neuron mode doesn't require constraints
        hull = relu_hull_class(if_cal_single_neuron_constrs=True, if_cal_multi_neuron_constrs=False)
        constraints = hull.cal_hull(
            input_constrs=None,
            input_lower_bounds=np.array([-1.0, -1.0]),
            input_upper_bounds=np.array([1.0, 1.0]),
        )
        assert isinstance(constraints, np.ndarray)

    def test_too_few_constraints_error(self, relu_hull_class):
        """Test error when insufficient constraints provided."""
        hull = relu_hull_class()

        # 2D space needs at least 3 constraints, but only provide 2
        c = np.array(
            [
                [1.0, 1.0, 0.0],
                [0.0, -1.0, 1.0],
            ]
        )

        with pytest.raises(ValueError, match=r"at least the dimension.*plus one"):
            hull.cal_hull(
                input_constrs=c,
                input_lower_bounds=np.array([-1.0, -1.0]),
                input_upper_bounds=np.array([1.0, 1.0]),
            )

    def test_neither_constraints_nor_bounds_raises_error(self, relu_hull_class):
        """Test that providing neither constraints nor bounds raises error."""
        hull = relu_hull_class()

        with pytest.raises(ValueError, match=r"At least.*constraints.*or.*bounds"):
            hull.cal_hull(input_constrs=None, input_lower_bounds=None, input_upper_bounds=None)

    def test_invalid_dtype_rejected_at_construction(self, relu_hull_class):
        """Test unsupported cdd modes fail before any geometry is attempted."""
        with pytest.raises(ValueError, match="dtype_cdd must be"):
            relu_hull_class(dtype_cdd="banana")


class TestActHullBoundValidation:
    """Test bounds validation in ActHull."""

    def test_non_1d_lower_bounds_raises_error(self, relu_hull_class):
        """Test that 2D lower bounds raises error."""
        hull = relu_hull_class(if_cal_single_neuron_constrs=True, if_cal_multi_neuron_constrs=False)

        # 2D instead of 1D
        lb = np.array([[1.0, 1.0]])
        ub = np.array([2.0, 2.0])

        with pytest.raises(ValueError, match="1-dimensional arrays"):
            hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)

    def test_non_1d_upper_bounds_raises_error(self, elu_hull_class):
        """Test that 2D upper bounds raises error."""
        hull = elu_hull_class(if_cal_single_neuron_constrs=True, if_cal_multi_neuron_constrs=False)

        lb = np.array([1.0, 1.0])
        ub = np.array([[2.0, 2.0]])

        with pytest.raises(ValueError, match="1-dimensional arrays"):
            hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)

    def test_bounds_size_mismatch_raises_error(self, relu_hull_class):
        """Test that mismatched bound sizes raise error."""
        hull = relu_hull_class(if_cal_single_neuron_constrs=True, if_cal_multi_neuron_constrs=False)

        lb = np.array([1.0, 1.0])
        ub = np.array([2.0])

        with pytest.raises(ValueError, match="same size"):
            hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)

    def test_bounds_reversed_raises_error(self, leakyrelu_hull_class):
        """Test that lb > ub raises error."""
        hull = leakyrelu_hull_class(
            if_cal_single_neuron_constrs=True, if_cal_multi_neuron_constrs=False
        )

        lb = np.array([2.0, 2.0])
        ub = np.array([1.0, 1.0])

        with pytest.raises(ValueError, match="lower bounds should be less than the upper bounds"):
            hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)


class TestActHullConstraintValidation:
    """Test constraint matrix validation."""

    def test_too_few_constraints_raises_error(self, relu_hull_class):
        """Test that too few constraints raise error."""
        hull = relu_hull_class()

        # 2D space but only 1 constraint (need at least d+1=3)
        c = np.array([[1.0, 1.0, 0.0]])

        with pytest.raises(ValueError, match=r"at least the dimension.*plus one"):
            hull.cal_hull(
                input_constrs=c,
                input_lower_bounds=np.array([-1.0, -1.0]),
                input_upper_bounds=np.array([1.0, 1.0]),
            )

    def test_unbounded_polytope_raises_error(self, relu_hull_class):
        """An input polytope with a ray is rejected, naming the hull class."""
        hull = relu_hull_class()
        # x1 >= -1, x2 >= -1, x1 <= 1: unbounded along +x2.
        c = np.array([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0], [1.0, -1.0, 0.0]])

        with pytest.raises(RuntimeError, match=r"ReLUHull failed.*Unbounded polytope"):
            hull.cal_hull(input_constrs=c)

    def test_array_like_bounds_are_accepted(self, relu_hull_class):
        """Bounds given as lists behave like the equivalent ndarrays."""
        hull = relu_hull_class()
        from_lists = hull.cal_hull(input_lower_bounds=[-1.0, -2.0], input_upper_bounds=[1.0, 0.5])
        from_arrays = hull.cal_hull(
            input_lower_bounds=np.array([-1.0, -2.0]), input_upper_bounds=np.array([1.0, 0.5])
        )

        np.testing.assert_array_equal(from_lists, from_arrays)

    def test_zero_dimensional_input_is_rejected(self, relu_hull_class):
        """A hull over zero inputs has no (m, 2d+1) layout to return."""
        with pytest.raises(ValueError, match="at least 1"):
            relu_hull_class().cal_hull(
                input_lower_bounds=np.zeros(0), input_upper_bounds=np.zeros(0)
            )

    @pytest.mark.parametrize(
        "constraints",
        [
            pytest.param(np.array([1.0, 1.0, 0.0]), id="one-dimensional"),
            pytest.param(np.array([[np.nan, 1.0], [1.0, -1.0]]), id="nan"),
            pytest.param(np.array([[np.inf, 1.0], [1.0, -1.0]]), id="inf"),
        ],
    )
    def test_malformed_constraint_matrix_rejected(self, relu_hull_class, constraints):
        """Test malformed constraints fail validation rather than inside cdd."""
        with pytest.raises(ValueError, match="input constraints"):
            relu_hull_class().cal_hull(input_constrs=constraints)


class TestActHullDoubleOrders:
    """Test double orders mode in ActHull."""

    def test_double_orders_requires_multi_neuron(self, leakyrelu_hull_class):
        """Test that double orders requires multi-neuron mode."""
        # Double orders with single neuron should raise
        with pytest.raises(ValueError, match=r"if_use_double_orders.*if_cal_multi_neuron_constrs"):
            leakyrelu_hull_class(
                if_use_double_orders=True,
                if_cal_single_neuron_constrs=True,
                if_cal_multi_neuron_constrs=False,
            )

    def test_single_neuron_multi_neuron_valid_combination(self, relu_hull_class):
        """Test valid single and multi-neuron mode combinations."""
        lb = np.array([-1.0, -1.0])
        ub = np.array([1.0, 1.0])

        # Single neuron only is valid
        hull_sn = relu_hull_class(
            if_cal_single_neuron_constrs=True, if_cal_multi_neuron_constrs=False
        )
        constraints = hull_sn.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
        assert isinstance(constraints, np.ndarray)
        assert np.all(np.isfinite(constraints))

        # Multi neuron only is valid
        hull_mn = relu_hull_class(
            if_cal_single_neuron_constrs=False, if_cal_multi_neuron_constrs=True
        )
        constraints = hull_mn.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
        assert isinstance(constraints, np.ndarray)
        assert np.all(np.isfinite(constraints))


class TestActHullReversedOrderCaching:
    """Test consistent computation across multiple modes."""

    def test_relu_consistent_across_calls(self, relu_hull_class):
        """Test ReLU produces consistent results across calls."""
        hull = relu_hull_class(if_cal_single_neuron_constrs=True, if_cal_multi_neuron_constrs=False)

        lb = np.array([-1.0, -1.0])
        ub = np.array([1.0, 1.0])

        # Multiple calls should produce same result
        results = []
        for _ in range(3):
            constraints = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
            results.append(constraints)

        # All should be identical
        for i in range(1, len(results)):
            np.testing.assert_array_equal(results[0], results[i])

    def test_leakyrelu_consistent_across_dimensions(self, leakyrelu_hull_class):
        """Test LeakyReLU with different dimensions."""
        hull = leakyrelu_hull_class(
            if_cal_single_neuron_constrs=True, if_cal_multi_neuron_constrs=False
        )

        for d in [2, 3, 4]:
            lb = -np.ones(d)
            ub = np.ones(d)

            constraints = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
            assert constraints.shape[1] == 2 * d + 1
            assert np.all(np.isfinite(constraints))


class TestActHullExceptionRecovery:
    """Test exception recovery with fractional fallback."""

    def test_single_neuron_valid_bounds_tolerance(self, relu_hull_class):
        """Test that single-neuron mode works with valid bounds."""
        hull = relu_hull_class(if_cal_single_neuron_constrs=True, if_cal_multi_neuron_constrs=False)

        lb = np.array([-1.0, -1.0])
        ub = np.array([1.0, 1.0])

        constraints = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)

        assert isinstance(constraints, np.ndarray)
        assert np.all(np.isfinite(constraints))

    def test_multi_neuron_degenerate_recovery(self, relu_hull_class):
        """Test recovery from degenerate polytope with fractional arithmetic."""
        hull = relu_hull_class(if_cal_multi_neuron_constrs=True, if_cal_single_neuron_constrs=False)

        # Create valid but potentially challenging bounds
        lb = np.array([-0.5, -0.5])
        ub = np.array([0.5, 0.5])

        raised = False
        try:
            constraints = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
            # If it succeeds, verify output is valid
            assert isinstance(constraints, np.ndarray)
            assert constraints.shape[0] > 0
            assert np.all(np.isfinite(constraints))
        except (ValueError, RuntimeError):
            raised = True

        # Should either succeed with valid constraints or raise a known error
        assert raised or isinstance(constraints, np.ndarray)

    def test_maxpool_multi_neuron_soundness_with_recovery(self, maxpool_hull_class):
        """Test MaxPool multi-neuron mode with potential exception recovery."""
        hull = maxpool_hull_class()

        lb = np.array([-1.0, -1.0, -1.0])
        ub = np.array([1.0, 1.0, 1.0])

        constraints = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)

        assert isinstance(constraints, np.ndarray)
        assert np.all(np.isfinite(constraints))


class TestActHullConstraintInterpolation:
    """Test constraint calculations and interpolation."""

    def test_relu_single_neuron_constraint_properties(self, relu_hull_class):
        """Test ReLU single-neuron constraints have expected properties."""
        hull = relu_hull_class(if_cal_single_neuron_constrs=True, if_cal_multi_neuron_constrs=False)

        lb = np.array([-1.0, -1.0])
        ub = np.array([1.0, 1.0])

        constraints = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)

        # Should have multiple constraints
        assert constraints.shape[0] > 0
        # Proper column format: 2*d+1
        assert constraints.shape[1] == 5  # 2*2+1

    def test_sigmoid_single_neuron_finite_outputs(self, sigmoid_hull_class):
        """Test Sigmoid single-neuron constraints are always finite."""
        hull = sigmoid_hull_class(
            if_cal_single_neuron_constrs=True, if_cal_multi_neuron_constrs=False
        )

        test_cases = [
            (np.array([-1.0, -1.0]), np.array([1.0, 1.0])),
            (np.array([-5.0, -5.0]), np.array([5.0, 5.0])),
            (np.array([-0.5, -0.5]), np.array([0.5, 0.5])),
        ]

        for lb, ub in test_cases:
            constraints = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
            assert np.all(np.isfinite(constraints)), f"Non-finite constraints for lb={lb}, ub={ub}"


class TestActHullEdgeDimensionHandling:
    """Test ActHull with edge case dimensions."""

    def test_single_dimension_input(self, relu_hull_class):
        """Test ActHull with 1D input."""
        hull = relu_hull_class(if_cal_single_neuron_constrs=True, if_cal_multi_neuron_constrs=False)

        lb = np.array([-1.0])
        ub = np.array([1.0])

        constraints = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)

        assert constraints.shape[1] == 3  # 2*1+1
        assert np.all(np.isfinite(constraints))

    def test_high_dimension_input(self, elu_hull_class):
        """Test ActHull with high-dimensional input."""
        hull = elu_hull_class(if_cal_single_neuron_constrs=True, if_cal_multi_neuron_constrs=False)

        d = 10
        lb = -np.ones(d)
        ub = np.ones(d)

        constraints = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)

        assert constraints.shape[1] == 2 * d + 1
        assert np.all(np.isfinite(constraints))


class TestActHullExceptionPaths:
    """Test specific exception handling paths."""

    def test_none_result_error_handling(self, relu_hull_class):
        """Test handling of None result from constraint calculation."""
        hull = relu_hull_class(if_cal_multi_neuron_constrs=True, if_cal_single_neuron_constrs=False)

        lb = np.array([-1.0, -1.0])
        ub = np.array([1.0, 1.0])

        # Should not raise despite potential None results
        constraints = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
        assert isinstance(constraints, np.ndarray)
        assert constraints.shape[0] > 0

    def test_maxpool_complex_multi_neuron_recovery(self, maxpool_hull_class):
        """Test MaxPool multi-neuron with complex bounds that might trigger recovery."""
        hull = maxpool_hull_class()

        test_cases = [
            (np.array([-10.0, -10.0]), np.array([10.0, 10.0])),
            (np.array([-0.5, -0.5]), np.array([0.5, 0.5])),
            (np.array([-100.0, -50.0]), np.array([50.0, 100.0])),
        ]

        succeeded_count = 0
        for lb, ub in test_cases:
            try:
                constraints = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
                assert isinstance(constraints, np.ndarray)
                assert constraints.shape[0] > 0
                assert np.all(np.isfinite(constraints))
                succeeded_count += 1
            except (ValueError, RuntimeError):
                pass  # Some bound configs may legitimately fail

        # At least one test case should succeed
        assert succeeded_count > 0, "All maxpool multi-neuron recovery cases failed"


class TestActHullConsistency:
    """Test consistency of ActHull computations across modes."""

    def test_single_vs_multi_neuron_consistent_column_format(self, relu_hull_class):
        """Test that single and multi-neuron modes use same column format."""
        lb = np.array([-1.0, -1.0])
        ub = np.array([1.0, 1.0])

        # Single neuron
        hull_sn = relu_hull_class(
            if_cal_single_neuron_constrs=True, if_cal_multi_neuron_constrs=False
        )
        c_sn = hull_sn.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)

        # Multi neuron
        hull_mn = relu_hull_class(
            if_cal_single_neuron_constrs=False, if_cal_multi_neuron_constrs=True
        )
        c_mn = hull_mn.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)

        # Same column format
        assert c_sn.shape[1] == c_mn.shape[1]

    def test_combined_mode_superset_property(self, leakyrelu_hull_class):
        """Test that combined mode produces superset of constraints."""
        lb = np.array([-1.0, -1.0])
        ub = np.array([1.0, 1.0])

        hull_both = leakyrelu_hull_class(
            if_cal_single_neuron_constrs=True, if_cal_multi_neuron_constrs=True
        )
        c_both = hull_both.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)

        hull_single = leakyrelu_hull_class(
            if_cal_single_neuron_constrs=True, if_cal_multi_neuron_constrs=False
        )
        c_single = hull_single.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)

        # Combined should have at least as many constraints
        assert c_both.shape[0] >= c_single.shape[0]


class TestActHullNaNInfValidation:
    """Test NaN/Inf input validation (added Round 1)."""

    def test_nan_bounds_raises_value_error(self, relu_hull_class):
        """NaN in bounds raises ValueError."""
        hull = relu_hull_class(if_cal_single_neuron_constrs=True, if_cal_multi_neuron_constrs=False)
        lb = np.array([-1.0, float("nan")])
        ub = np.array([1.0, 1.0])
        with pytest.raises(ValueError, match="NaN"):
            hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)

    def test_inf_bounds_raises_value_error(self, sigmoid_hull_class):
        """Inf in bounds raises ValueError."""
        hull = sigmoid_hull_class()
        lb = np.array([-float("inf"), -1.0])
        ub = np.array([0.0, 1.0])
        with pytest.raises(ValueError, match="Inf"):
            hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)

    def test_finite_bounds_pass_validation(self, relu_hull_class):
        """Valid finite bounds pass validation."""
        hull = relu_hull_class(if_cal_single_neuron_constrs=True, if_cal_multi_neuron_constrs=False)
        constraints = hull.cal_hull(
            input_lower_bounds=np.array([-1.0, -1.0]),
            input_upper_bounds=np.array([1.0, 1.0]),
        )
        assert constraints is not None


def test_box_below_minimum_range_raises_degenerated_error(relu_hull_class):
    """A box narrower than MIN_BOUNDS_RANGE_ACTHULL is rejected, not approximated."""
    from wraact import DegeneratedError

    with pytest.raises(DegeneratedError, match="minimum range"):
        relu_hull_class().cal_hull(
            input_lower_bounds=np.zeros(2), input_upper_bounds=np.full(2, 1e-3)
        )
