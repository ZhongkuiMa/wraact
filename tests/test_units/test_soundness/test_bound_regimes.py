"""Graph containment of public hulls on unusual input-bound regimes.

Covers magnitude spreads, zero crossings at extreme scales, all-positive and
all-negative boxes, singleton boxes, and a single dominant MaxPool piece.
Every sampled graph point must satisfy every returned constraint.
"""

__docformat__ = "restructuredtext"

from itertools import product

import numpy as np
import pytest

from wraact import (
    ELUHull,
    LeakyReLUHull,
    LeakyReLUHullWithOneY,
    MaxPoolHull,
    MaxPoolHullDLP,
    MaxPoolHullWithOneY,
    ReLUHull,
    ReLUHullWithOneY,
    SigmoidHull,
    SigmoidHullWithOneY,
    TanhHull,
)
from wraact._functions import elu_np, leakyrelu_np, relu_np, sigmoid_np, tanh_np


def _max(x: np.ndarray) -> np.ndarray:
    return np.max(x, axis=1, keepdims=True)


def _sample_box(lb: np.ndarray, ub: np.ndarray) -> np.ndarray:
    """Return deterministic interior samples, every corner, and the center."""
    rng = np.random.default_rng(20261205)
    corners = np.asarray(list(product(*zip(lb, ub, strict=True))), dtype=np.float64)
    return np.vstack((rng.uniform(lb, ub, size=(2048, lb.size)), corners, (lb + ub) / 2.0))


def _assert_contains(constraints: np.ndarray, x: np.ndarray, y: np.ndarray) -> None:
    """Assert ``b + A [x; y] >= 0`` up to a residual relative to the row scale."""
    assert np.all(np.isfinite(constraints))
    points = np.hstack((x, y))
    margins = constraints[:, :1] + constraints[:, 1:] @ points.T
    scale = 1.0 + np.abs(constraints[:, :1]) + np.abs(constraints[:, 1:]) @ np.abs(points).T
    assert np.min(margins / scale) >= -1e-12


def _a(*values: float) -> np.ndarray:
    return np.array(values, dtype=np.float64)


_FULL_OUTPUT_CASES = [
    pytest.param(ReLUHull, relu_np, _a(-1e-3, -1e3, -0.1), _a(10, 2e3, 100), id="relu-magnitudes"),
    pytest.param(ReLUHull, relu_np, -0.05 * np.ones(4), 0.05 * np.ones(4), id="relu-sym-small"),
    pytest.param(ReLUHull, relu_np, -100 * np.ones(4), 100 * np.ones(4), id="relu-sym-large"),
    pytest.param(
        LeakyReLUHull,
        leakyrelu_np,
        _a(-0.05, -1e3, -0.025),
        _a(0.05, 1e3, 0.025),
        id="leaky-near-zero",
    ),
    pytest.param(
        LeakyReLUHull,
        leakyrelu_np,
        -_a(0.1, 1, 10, 100),
        2 * _a(0.1, 1, 10, 100),
        id="leaky-asymmetric-scales",
    ),
    pytest.param(LeakyReLUHull, leakyrelu_np, _a(-10, -5), _a(-1, -0.5), id="leaky-all-negative"),
    pytest.param(LeakyReLUHull, leakyrelu_np, _a(0.5, 1), _a(5, 10), id="leaky-all-positive"),
    pytest.param(LeakyReLUHull, leakyrelu_np, _a(-5, 0.5, -1), _a(1, 5, 1), id="leaky-mixed-signs"),
    pytest.param(ELUHull, elu_np, _a(-10, -1, -0.1), _a(0.1, 1, 10), id="elu-crossings"),
    pytest.param(ELUHull, elu_np, _a(-0.1, -0.1, -0.1), _a(10, 100, 1e3), id="elu-wide-positive"),
    pytest.param(ELUHull, elu_np, _a(-1e3, -100, -10), _a(0.1, 0.01, 1e-3), id="elu-wide-negative"),
    pytest.param(SigmoidHull, sigmoid_np, _a(-10, -0.05, -5), _a(-5, 0.05, 5), id="sigmoid-mixed"),
    pytest.param(
        SigmoidHull, sigmoid_np, _a(-1e6, -1e5, -1e4), _a(1e4, 1e5, 1e6), id="sigmoid-huge"
    ),
    pytest.param(
        TanhHull, tanh_np, _a(-100, -1e-4, -10), _a(1e-4, 100, 10), id="tanh-extreme-crossing"
    ),
    pytest.param(TanhHull, tanh_np, -1e5 * np.ones(2), 1e5 * np.ones(2), id="tanh-huge"),
    pytest.param(
        MaxPoolHull, _max, _a(-1e3, -0.05, -10, 1), _a(-100, 0.05, 10, 1e3), id="maxpool-extreme"
    ),
    pytest.param(MaxPoolHull, _max, _a(-0.05, -1, -1e6), _a(0.05, 1, 1e6), id="maxpool-magnitudes"),
    pytest.param(MaxPoolHull, _max, _a(1, 2, 3), _a(1, 2, 3), id="maxpool-singleton"),
    pytest.param(
        MaxPoolHull, _max, _a(100, -1, -1, -1), _a(200, 1, 1, 1), id="maxpool-dominant-piece"
    ),
    pytest.param(MaxPoolHullDLP, _max, _a(0.5, 0.5, 0.5), _a(1, 1, 1), id="dlp-all-positive"),
    pytest.param(MaxPoolHullDLP, _max, _a(0, 0), _a(0.1, 0.1), id="dlp-narrow"),
]


@pytest.mark.parametrize(("hull_class", "function", "lb", "ub"), _FULL_OUTPUT_CASES)
def test_full_output_hull_contains_graph(hull_class, function, lb, ub):
    """Default-mode hulls stay sound on unusual bound regimes."""
    constraints = hull_class().cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
    x = _sample_box(lb, ub)

    _assert_contains(constraints, x, function(x))


def test_maxpool_dlp_single_neuron_mode_contains_graph_in_high_dimension():
    """Single-neuron-only DLP constraints stay sound for d = 6."""
    lb, ub = -np.ones(6), np.ones(6)
    hull = MaxPoolHullDLP(if_cal_single_neuron_constrs=True, if_cal_multi_neuron_constrs=False)
    constraints = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
    x = _sample_box(lb, ub)

    _assert_contains(constraints, x, _max(x))


def test_relu_hull_with_extra_input_constraints_contains_graph():
    """An explicit input polytope intersected with the box keeps the hull sound."""
    c = np.array([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0], [-1.0, -1.0, 0.0]])
    lb, ub = -np.ones(2), np.ones(2)
    constraints = ReLUHull().cal_hull(input_constrs=c, input_lower_bounds=lb, input_upper_bounds=ub)
    x = _sample_box(lb, ub)
    x = x[np.all(c[:, :1] + c[:, 1:] @ x.T >= 0, axis=0)]

    assert len(x) > 0
    _assert_contains(constraints, x, relu_np(x))


_ONE_Y_CASES = [
    *[
        pytest.param(
            SigmoidHullWithOneY, sigmoid_np, {"n_output_constraints": n}, id=f"sigmoid-n{n}"
        )
        for n in (1, 3, 5)
    ],
    *[
        pytest.param(
            ReLUHullWithOneY,
            relu_np,
            {"dtype_cdd": dtype, "n_output_constraints": n},
            id=f"relu-{dtype}-n{n}",
        )
        for dtype in ("float", "fraction")
        for n in (1, 2)
    ],
    pytest.param(
        LeakyReLUHullWithOneY, leakyrelu_np, {"dtype_cdd": "fraction"}, id="leaky-fraction"
    ),
]


@pytest.mark.parametrize(("hull_class", "function", "kwargs"), _ONE_Y_CASES)
def test_one_y_hull_contains_first_output(hull_class, function, kwargs):
    """OneY hulls bound the first output for every option combination."""
    lb, ub = -np.ones(2), np.ones(2)
    constraints = hull_class(**kwargs).cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
    x = _sample_box(lb, ub)

    _assert_contains(constraints, x, function(x[:, :1]))


@pytest.mark.parametrize(
    ("lb", "ub"),
    [
        pytest.param(-np.ones(3), np.ones(3), id="unit-3d"),
        pytest.param(-0.5 * np.ones(3), 0.5 * np.ones(3), id="half-3d"),
        pytest.param(-10 * np.ones(2), 10 * np.ones(2), id="wide-2d"),
    ],
)
def test_maxpool_one_y_hull_contains_graph(lb, ub):
    """MaxPool OneY constraints hold on symmetric boxes of several sizes."""
    constraints = MaxPoolHullWithOneY().cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
    x = _sample_box(lb, ub)

    _assert_contains(constraints, x, _max(x))
