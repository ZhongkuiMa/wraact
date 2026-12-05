"""Behavioral contracts separating the public MaxPool hull methods."""

__docformat__ = "restructuredtext"

import numpy as np
import pytest

from wraact import (
    MaxPoolHull,
    MaxPoolHullDLP,
    MaxPoolHullDLPWithOneY,
    MaxPoolHullWithOneY,
    UnsupportedDomainError,
)


def test_exact_and_dlp_one_y_are_sibling_public_methods() -> None:
    """Exact OneY must not satisfy the DLP method identity contract."""
    assert not isinstance(MaxPoolHullWithOneY(), MaxPoolHullDLPWithOneY)


def test_exact_and_dlp_one_y_emit_distinct_constraints() -> None:
    """The sibling public methods must retain distinct observable geometry."""
    lb = np.array([0.2, 0.5, 0.1])
    ub = np.array([2.0, 3.0, 1.5])

    dlp = MaxPoolHullDLPWithOneY().cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
    direct = MaxPoolHullWithOneY().cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)

    assert dlp.shape == direct.shape
    assert not np.allclose(dlp, direct)


def test_dlp_rejects_signed_input_polytope() -> None:
    """Keep the DLP non-negative-domain precondition visible to callers."""
    lb = np.array([-0.1, 0.2, 0.3])
    ub = np.array([1.0, 1.2, 1.3])

    with pytest.raises(UnsupportedDomainError, match="requires a non-negative input polytope"):
        MaxPoolHullDLP().cal_hull(
            input_lower_bounds=lb,
            input_upper_bounds=ub,
        )


@pytest.mark.parametrize("hull_type", [MaxPoolHullDLP, MaxPoolHullDLPWithOneY])
def test_dlp_rejects_negative_input_within_numeric_tolerance(hull_type: type) -> None:
    """Do not weaken the DLP mathematical premise by a numeric tolerance."""
    lb = np.array([0.2, 0.2, -2.5e-5])
    ub = np.array([0.5, 2.0, 0.2])

    with pytest.raises(UnsupportedDomainError, match="requires a non-negative input polytope"):
        hull_type().cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)


def test_dlp_checks_domain_before_single_vertex_shortcut() -> None:
    """A degenerate polytope must not bypass the DLP domain contract."""
    point = np.array([-1.0, -2.0])

    with pytest.raises(UnsupportedDomainError, match="requires a non-negative input polytope"):
        MaxPoolHullDLP().cal_hull(input_lower_bounds=point, input_upper_bounds=point)


def test_dlp_and_direct_methods_emit_distinct_constraints() -> None:
    """Prevent a named MaxPool method from silently routing to the other one."""
    lb = np.array([0.2, 0.5, 0.1])
    ub = np.array([2.0, 3.0, 1.5])

    dlp = MaxPoolHullDLP().cal_hull(
        input_lower_bounds=lb,
        input_upper_bounds=ub,
    )
    direct = MaxPoolHull().cal_hull(
        input_lower_bounds=lb,
        input_upper_bounds=ub,
    )

    assert dlp.shape == direct.shape
    assert not np.allclose(dlp, direct)


def test_dlp_contains_corner_that_exposes_piece_orientation() -> None:
    """Keep affine-piece values oriented independently of H-rep row signs."""
    lb = np.array([0.2, 0.5, 0.1])
    ub = np.array([2.0, 3.0, 1.5])
    constraints = MaxPoolHullDLP().cal_hull(
        input_lower_bounds=lb,
        input_upper_bounds=ub,
    )
    x = np.array([0.2, 3.0, 0.1])
    point = np.append(x, np.max(x))

    assert np.min(constraints[:, 0] + constraints[:, 1:] @ point) >= -1e-8


@pytest.mark.parametrize("hull_class", [MaxPoolHull, MaxPoolHullDLP])
@pytest.mark.parametrize("d", [2, 3, 4])
def test_single_neuron_constraints_are_stable_across_cached_calls(hull_class, d) -> None:
    """A second call for the same dimension (served from the cache) is identical."""
    lb, ub = -np.ones(d), np.ones(d)

    first = hull_class.cal_sn_constrs(lb, ub)
    second = hull_class.cal_sn_constrs(lb, ub)

    np.testing.assert_array_equal(first, second)
