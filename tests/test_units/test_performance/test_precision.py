"""Numerical stability checks for activation hull construction."""

__docformat__ = "restructuredtext"

import numpy as np
import pytest

from wraact import DegeneratedError
from wraact._functions import relu_np


class TestNumericalStability:
    """Check explicit small, large, and high-dimensional boundaries."""

    def test_very_small_constraint_margins(self, relu_hull_class):
        """Reject ranges below the documented minimum polytope size."""
        hull = relu_hull_class()
        lb = np.array([-1e-3, -1e-3])
        ub = np.array([1e-3, 1e-3])

        with pytest.raises(DegeneratedError, match="Polytope too small"):
            hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)

    def test_very_large_constraint_bounds(self, relu_hull_class):
        """Keep constraints finite across a large input range."""
        hull = relu_hull_class()
        lb = np.array([-1e6, -1e6])
        ub = np.array([1e6, 1e6])

        result = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)

        assert np.all(np.isfinite(result)), "Large bounds produced inf/nan"
        for x in (
            np.array([-1e6, -1e6]),
            np.array([0.0, 0.0]),
            np.array([1e6, 1e6]),
        ):
            point = np.concatenate([x, relu_np(x)])
            constraints = result[:, 0] + result[:, 1:] @ point
            assert np.all(np.isfinite(constraints)), f"Non-finite constraint at {x}"

    def test_tanh_high_dimension(self, tanh_hull_class):
        """Keep high-dimensional Tanh constraints finite."""
        constraints = tanh_hull_class().cal_hull(
            input_lower_bounds=-2.0 * np.ones(6),
            input_upper_bounds=2.0 * np.ones(6),
        )

        assert isinstance(constraints, np.ndarray)
        assert np.all(np.isfinite(constraints))

    def test_maxpool_high_dimension(self, maxpool_hull_class):
        """Keep high-dimensional MaxPool shape and values valid."""
        dimension = 7
        constraints = maxpool_hull_class().cal_hull(
            input_lower_bounds=-np.ones(dimension),
            input_upper_bounds=np.ones(dimension),
        )

        assert constraints.shape[1] == dimension + 2
        assert np.all(np.isfinite(constraints))
