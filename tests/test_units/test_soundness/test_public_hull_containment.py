"""Strict graph-containment checks for every public activation-hull surface."""

__docformat__ = "restructuredtext"

from itertools import product

import numpy as np
import pytest

from wraact import (
    ELUHull,
    ELUHullWithOneY,
    LeakyReLUHull,
    LeakyReLUHullWithOneY,
    MaxPoolHull,
    MaxPoolHullDLP,
    MaxPoolHullDLPWithOneY,
    MaxPoolHullWithOneY,
    ReLUHull,
    ReLUHullWithOneY,
    SigmoidHull,
    SigmoidHullWithOneY,
    TanhHull,
    TanhHullWithOneY,
)
from wraact._functions import elu_np, leakyrelu_np, relu_np, sigmoid_np, tanh_np

_ELEMENTWISE_HULLS = [
    pytest.param(ReLUHull, relu_np, id="relu"),
    pytest.param(LeakyReLUHull, leakyrelu_np, id="leakyrelu"),
    pytest.param(ELUHull, elu_np, id="elu"),
    pytest.param(SigmoidHull, sigmoid_np, id="sigmoid"),
    pytest.param(TanhHull, tanh_np, id="tanh"),
]

_ONE_Y_HULLS = [
    pytest.param(ReLUHullWithOneY, relu_np, id="relu"),
    pytest.param(LeakyReLUHullWithOneY, leakyrelu_np, id="leakyrelu"),
    pytest.param(ELUHullWithOneY, elu_np, id="elu"),
    pytest.param(SigmoidHullWithOneY, sigmoid_np, id="sigmoid"),
    pytest.param(TanhHullWithOneY, tanh_np, id="tanh"),
]


def _sample_box(lb: np.ndarray, ub: np.ndarray) -> np.ndarray:
    """Return deterministic interior samples plus every box corner."""
    rng = np.random.default_rng(20261007)
    random_points = rng.uniform(lb, ub, size=(1024, lb.size))
    corners = np.asarray(list(product(*zip(lb, ub, strict=True))), dtype=np.float64)
    return np.vstack((random_points, corners, lb, ub, (lb + ub) / 2.0))


def _assert_contains(constraints: np.ndarray, x: np.ndarray, y: np.ndarray) -> None:
    """Assert every concrete graph point satisfies every returned constraint."""
    points = np.hstack((x, y))
    margins = constraints[:, :1] + constraints[:, 1:] @ points.T
    assert np.all(np.isfinite(constraints))
    assert np.min(margins) >= -1e-8


@pytest.mark.parametrize(("hull_class", "activation"), _ELEMENTWISE_HULLS)
@pytest.mark.parametrize("mode", ["multi", "single", "combined", "double"])
def test_elementwise_public_hulls_contain_asymmetric_graph(hull_class, activation, mode):
    """Check all full-output modes on a non-symmetric, mixed-sign box."""
    lb = np.array([-2.0, -0.5, -0.1])
    ub = np.array([0.3, 1.7, 2.5])
    kwargs = {
        "if_cal_single_neuron_constrs": mode in {"single", "combined"},
        "if_cal_multi_neuron_constrs": mode != "single",
        "if_use_double_orders": mode == "double",
    }
    constraints = hull_class(**kwargs).cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
    x = _sample_box(lb, ub)

    _assert_contains(constraints, x, activation(x))


@pytest.mark.parametrize(("hull_class", "activation"), _ONE_Y_HULLS)
def test_one_y_public_hulls_contain_asymmetric_graph(hull_class, activation):
    """Check single-output hulls against the first activation coordinate."""
    lb = np.array([-2.0, -0.5, 0.2])
    ub = np.array([0.3, 1.7, 2.5])
    constraints = hull_class().cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
    x = _sample_box(lb, ub)

    _assert_contains(constraints, x, activation(x[:, :1]))


@pytest.mark.parametrize(("hull_class", "activation"), _ELEMENTWISE_HULLS)
@pytest.mark.parametrize("point", [-1.0, 0.0, 1.0])
def test_elementwise_singletons_are_finite_and_exact(hull_class, activation, point):
    """Require finite equality constraints on every singleton activation graph."""
    lb = ub = np.array([point], dtype=np.float64)
    constraints = hull_class().cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
    x = lb.reshape(1, 1)
    y = np.asarray(activation(x), dtype=np.float64)

    _assert_contains(constraints, x, y)
    for offset in (-1e-4, 1e-4):
        perturbed = np.hstack((x, y + offset))
        margins = constraints[:, :1] + constraints[:, 1:] @ perturbed.T
        assert np.min(margins) < -1e-8


@pytest.mark.parametrize(("hull_class", "activation"), _ONE_Y_HULLS)
@pytest.mark.parametrize("point", [-1.0, 0.0, 1.0])
def test_one_y_fixed_target_is_finite_and_upper_bounded(hull_class, activation, point):
    """Require a finite exact upper bound when the extended coordinate is fixed."""
    lb = np.array([point, -1.0], dtype=np.float64)
    ub = np.array([point, 1.0], dtype=np.float64)
    constraints = hull_class().cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
    x = _sample_box(lb, ub)
    y = np.asarray(activation(x[:, :1]), dtype=np.float64)

    _assert_contains(constraints, x, y)
    perturbed = np.hstack((x, y + 1e-4))
    margins = constraints[:, :1] + constraints[:, 1:] @ perturbed.T
    assert np.min(margins) < -1e-8


@pytest.mark.parametrize(
    "hull",
    [
        pytest.param(ELUHull(), id="full"),
        pytest.param(ELUHull(if_use_double_orders=True), id="double"),
        pytest.param(ELUHullWithOneY(), id="one-y"),
    ],
)
def test_elu_hulls_contain_wide_crossing_domain(hull):
    """Keep the wide-domain ELU DLP anchored to the activation graph."""
    lb = np.array([-3.0])
    ub = np.array([5.0])
    x = np.vstack((_sample_box(lb, ub), np.zeros((1, 1))))

    constraints = hull.cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)

    _assert_contains(constraints, x, elu_np(x))


@pytest.mark.parametrize(
    "hull_class",
    [MaxPoolHull, MaxPoolHullWithOneY],
)
def test_maxpool_public_hulls_contain_asymmetric_graph(hull_class):
    """Check exact MaxPool surfaces on an asymmetric signed box."""
    lb = np.array([-3.0, -0.5, 0.2])
    ub = np.array([0.3, 1.7, 2.5])
    constraints = hull_class().cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
    x = _sample_box(lb, ub)

    _assert_contains(constraints, x, np.max(x, axis=1, keepdims=True))


@pytest.mark.parametrize("mode", ["single", "combined"])
def test_maxpool_constraint_modes_contain_asymmetric_graph(mode):
    """Check non-default MaxPool constraint modes with zero tolerated violations."""
    lb = np.array([-3.0, -0.5, 0.2])
    ub = np.array([0.3, 1.7, 2.5])
    constraints = MaxPoolHull(
        if_cal_single_neuron_constrs=True,
        if_cal_multi_neuron_constrs=mode == "combined",
    ).cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
    x = _sample_box(lb, ub)

    _assert_contains(constraints, x, np.max(x, axis=1, keepdims=True))


@pytest.mark.parametrize("hull_class", [MaxPoolHullDLP, MaxPoolHullDLPWithOneY])
def test_maxpool_dlp_hulls_contain_non_negative_graph(hull_class):
    """Check that the DLP premise includes exact zero, not only positive inputs."""
    lb = np.array([0.0, 0.5, 0.0])
    ub = np.array([2.0, 3.0, 1.5])
    constraints = hull_class().cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
    x = _sample_box(lb, ub)

    _assert_contains(constraints, x, np.max(x, axis=1, keepdims=True))


def _polygon_constraints(vertices: np.ndarray) -> np.ndarray:
    """Return ``b + A x >= 0`` rows for a convex polygon given in cyclic order."""
    center = vertices.mean(axis=0)
    rows = []
    for start, end in zip(vertices, np.roll(vertices, -1, axis=0), strict=True):
        normal = np.array([-(end - start)[1], (end - start)[0]])
        offset = -normal @ start
        if offset + normal @ center < 0:
            normal, offset = -normal, -offset
        rows.append(np.r_[offset, normal])
    return np.asarray(rows)


def _sample_polygon(vertices: np.ndarray) -> np.ndarray:
    """Return deterministic convex combinations plus the polygon vertices."""
    rng = np.random.default_rng(20261205)
    weights = rng.dirichlet(np.ones(len(vertices)), size=4096)
    return np.vstack((weights @ vertices, vertices))


@pytest.mark.parametrize(
    "hull",
    [
        pytest.param(ELUHull(if_cal_single_neuron_constrs=False), id="multi"),
        pytest.param(ELUHull(), id="combined"),
    ],
)
def test_elu_hull_contains_graph_with_vertex_on_dlp_kink(hull):
    """A polytope vertex exactly at the DLP kink keeps its true output value."""
    # The DLP kink is min(mid, -1.25) = -1.25, which is a polytope vertex.
    vertices = np.array([[-2.0, -2.0], [-0.5, -2.0], [-1.25, 1.0], [-2.0, 1.0]])
    constraints = hull.cal_hull(
        input_constrs=_polygon_constraints(vertices),
        input_lower_bounds=vertices.min(axis=0),
        input_upper_bounds=vertices.max(axis=0),
    )
    x = _sample_polygon(vertices)

    _assert_contains(constraints, x, elu_np(x))


@pytest.mark.parametrize(
    ("hull_class", "lb", "ub", "one_y"),
    [
        pytest.param(ReLUHull, [-1.0, -1.0], [1.0, -5e-5], False, id="full-last-dim"),
        pytest.param(ReLUHullWithOneY, [-1.0, -1.0], [-5e-5, 1.0], True, id="one-y-first-dim"),
    ],
)
def test_relu_hulls_contain_graph_with_sub_tolerance_bounds(hull_class, lb, ub, one_y):
    """Vertices with tiny non-zero coordinates still constrain the hull."""
    lb, ub = np.asarray(lb), np.asarray(ub)
    constraints = hull_class().cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
    x = _sample_box(lb, ub)

    _assert_contains(constraints, x, relu_np(x[:, :1] if one_y else x))


@pytest.mark.parametrize(
    ("hull_class", "activation"),
    [
        pytest.param(SigmoidHullWithOneY, sigmoid_np, id="sigmoid"),
        pytest.param(TanhHullWithOneY, tanh_np, id="tanh"),
    ],
)
def test_sshape_one_y_full_singleton_keeps_one_y_layout(hull_class, activation):
    """A singleton domain must not leak the elementwise ``(2d, 2d+1)`` layout."""
    lb = ub = np.full(3, 0.7)
    constraints = hull_class().cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)

    assert constraints.shape == (2, 5)
    _assert_contains(constraints, lb.reshape(1, -1), activation(lb[:1]).reshape(1, 1))


@pytest.mark.parametrize(
    ("hull_class", "activation"),
    [
        pytest.param(SigmoidHull, sigmoid_np, id="sigmoid"),
        pytest.param(TanhHull, tanh_np, id="tanh"),
        pytest.param(SigmoidHullWithOneY, sigmoid_np, id="sigmoid-one-y"),
        pytest.param(TanhHullWithOneY, tanh_np, id="tanh-one-y"),
    ],
)
def test_sshape_hulls_contain_short_concave_interval(hull_class, activation):
    """A short but non-singleton interval must not use singleton tangents."""
    lb = np.array([2.0])
    ub = np.array([2.0 + 1.8e-5])
    constraints = hull_class().cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
    x = np.linspace(lb, ub, 2001)
    points = np.hstack((x, activation(x)))

    # Strict: the former singleton path violated this interval by about 1e-11.
    assert np.min(constraints[:, :1] + constraints[:, 1:] @ points.T) >= -1e-15


@pytest.mark.parametrize("hull_class", [MaxPoolHullDLP, MaxPoolHullDLPWithOneY])
def test_maxpool_dlp_hulls_contain_graph_with_sub_tolerance_piece_gap(hull_class):
    """Vertices whose DLP piece gap is tiny but positive still bound beta."""
    lb = np.array([0.0, 5e-5])
    ub = np.array([1.87788678, 1.87793678])
    constraints = hull_class().cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
    x = _sample_box(lb, ub)

    _assert_contains(constraints, x, np.max(x, axis=1, keepdims=True))


_MAXPOOL_HULLS = [
    pytest.param(MaxPoolHull(), id="exact"),
    pytest.param(MaxPoolHullWithOneY(), id="exact-one-y"),
]


@pytest.mark.parametrize("hull", _MAXPOOL_HULLS)
@pytest.mark.parametrize(
    "vertices",
    [
        pytest.param(
            np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]), id="symmetric-box"
        ),
        pytest.param(
            np.array(
                [
                    [-0.5, -1.0],
                    [0.5, -1.0],
                    [1.0, -0.5],
                    [1.0, 0.5],
                    [0.5, 1.0],
                    [-0.5, 1.0],
                    [-1.0, 0.5],
                    [-1.0, -0.5],
                ]
            ),
            id="symmetric-octagon",
        ),
    ],
)
def test_maxpool_hulls_contain_graph_with_tied_beta(hull, vertices):
    """Tied maximal betas on a symmetric polytope must not each spend the slack."""
    # The redundant cut x1 + x2 >= -2 is tight at the corner where both
    # coordinates tie, so two input coordinates reach the same beta.
    constrs = np.vstack((_polygon_constraints(vertices), [2.0, 1.0, 1.0]))
    constraints = hull.cal_hull(
        input_constrs=constrs,
        input_lower_bounds=vertices.min(axis=0),
        input_upper_bounds=vertices.max(axis=0),
    )
    x = np.vstack((_sample_polygon(vertices), [[-1.0, -1.0]]))
    inside = np.all(constrs[:, :1] + constrs[:, 1:] @ x.T >= -1e-12, axis=0)
    x = x[inside]

    _assert_contains(constraints, x, np.max(x, axis=1, keepdims=True))


_SSHAPE_ONE_Y = [
    pytest.param(SigmoidHullWithOneY, sigmoid_np, id="sigmoid"),
    pytest.param(TanhHullWithOneY, tanh_np, id="tanh"),
]


@pytest.mark.parametrize(("hull_class", "activation"), _SSHAPE_ONE_Y)
@pytest.mark.parametrize("n_output_constraints", [1, 2, 3])
@pytest.mark.parametrize(
    ("lb", "ub"),
    [
        pytest.param([0.535, -2.912, -2.542], [1.448, 0.246, 1.189], id="wide"),
        pytest.param([-1e-8, -1.0], [1e-8, 1.0], id="near-point"),
    ],
)
def test_sshape_one_y_rows_are_upper_then_lower(
    hull_class, activation, n_output_constraints, lb, ub
):
    """Consumers split OneY rows by position: n upper rows, then n lower rows."""
    lb, ub = np.asarray(lb), np.asarray(ub)
    constraints = hull_class(n_output_constraints=n_output_constraints).cal_hull(
        input_lower_bounds=lb, input_upper_bounds=ub
    )
    n = n_output_constraints
    x = _sample_box(lb, ub)

    _assert_contains(constraints, x, activation(x[:, :1]))
    assert constraints.shape[0] == 2 * n
    assert np.all(constraints[:n, -1] < 0)
    assert np.all(constraints[n:, -1] > 0)


@pytest.mark.parametrize(
    ("lower", "upper"),
    [
        pytest.param(17.4266, 17.5292, id="tangent-not-converged"),
        pytest.param(17.144777847103505, 17.228631862714938, id="aux-point-outside"),
    ],
)
def test_tanh_hull_contains_deeply_saturated_interval(lower, upper):
    """Deep saturation falls back to the codomain instead of failing."""
    lb = np.array([lower, -1.0])
    ub = np.array([upper, 1.0])
    constraints = TanhHull().cal_hull(input_lower_bounds=lb, input_upper_bounds=ub)
    x = _sample_box(lb, ub)

    _assert_contains(constraints, x, tanh_np(x))
