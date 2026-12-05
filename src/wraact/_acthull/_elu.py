"""ELU activation hull computation."""

__docformat__ = "restructuredtext"
__all__ = ["ELUHull"]

import numpy as np
from numpy import ndarray

from wraact._acthull._relulike import ReLULikeHull
from wraact._constants import ELU_MAX_AUX_POINT, MIN_DLP_ANGLE
from wraact._functions import delu_np, elu_np


class ELUHull(ReLULikeHull):
    """Compute ELU graph constraints over a bounded input region.

    :param if_cal_single_neuron_constrs: Include coordinate-wise constraints
        derived from input bounds.
    :param if_cal_multi_neuron_constrs: Include joint constraints derived from
        the input polytope.
    :param if_use_double_orders: Repeat joint construction under reversed
        variable order.
    :param dtype_cdd: CDD arithmetic mode: ``"float"`` or ``"fraction"``.
    """

    @classmethod
    def cal_sn_constrs(
        cls,
        lb: ndarray,
        ub: ndarray,
    ) -> ndarray:
        """
        Calculate the single-neuron constraints of the function hull for ELU.

        We construct a *double-linear-piece* (DLP) function as the upper bound of
        the activation function and take upper constraints of the DLP function as
        the single-neuron constraints. Also, we construct constraints for the lower
        bound of the activation function.

        :param lb: The lower bounds of the input variables.
        :param ub: The upper bounds of the input variables.
        :return: The single-neuron constraints of the function hull.
        """
        d = lb.shape[0]
        rows: list[ndarray] = []
        for i, (lower, upper) in enumerate(zip(lb, ub, strict=True)):
            x_idx = 1 + i
            y_idx = 1 + d + i
            if lower == upper:
                equality_row = np.zeros(2 * d + 1, dtype=np.float64)
                equality_row[0] = -float(cls._f(lower))
                equality_row[y_idx] = 1.0
                rows.extend((equality_row, -equality_row))
                continue
            if lower >= 0.0:
                equality_row = np.zeros(2 * d + 1, dtype=np.float64)
                equality_row[x_idx] = -1.0
                equality_row[y_idx] = 1.0
                rows.extend((equality_row, -equality_row))
                continue

            y_lower = float(cls._f(lower))
            y_upper = float(cls._f(upper))
            upper_row = np.zeros(2 * d + 1, dtype=np.float64)
            upper_row[0] = -lower * (y_upper - y_lower)
            upper_row[x_idx] = y_upper - y_lower
            upper_row[y_idx] = lower - upper
            rows.append(upper_row)

            tangent_points = (lower, upper) if upper <= 0.0 else (lower, 0.0)
            for point in tangent_points:
                slope = float(cls._df(point))
                value = float(cls._f(point))
                lower_row = np.zeros(2 * d + 1, dtype=np.float64)
                lower_row[0] = slope * point - value
                lower_row[x_idx] = -slope
                lower_row[y_idx] = 1.0
                rows.append(lower_row)

        return np.asarray(rows)

    @classmethod
    def _construct_dlp(
        cls, idx: int, dim: int, lb: float, ub: float
    ) -> tuple[ndarray, float | None]:
        temp1, temp2 = [0.0] * idx, [0.0] * (dim - 1)

        yl = float(cls._f(lb))
        yu = float(cls._f(ub))
        if lb == ub:
            k = float(cls._df(lb))
            b = float(yl) - k * lb
            aux_lines = np.asarray([[b, *temp1, k, *temp2, -1.0]], dtype=np.float64)
            return aux_lines, None
        if lb >= ELU_MAX_AUX_POINT or ub <= ELU_MAX_AUX_POINT:
            k = (yu - yl) / (ub - lb)
            b = yu - k * ub
            aux_lines = np.asarray([[b, *temp1, k, *temp2, -1.0]], dtype=np.float64)
            return aux_lines, None

        # The intersection point of the two linear pieces should not be positive to
        # avoid large coefficients in the upper bound because the linear pieces are
        # too close to the upper bound.
        m = min((lb + ub) / 2.0, ELU_MAX_AUX_POINT)

        # ELU is convex, so each chord lies above the graph on its own
        # interval.  The two chords must meet at the graph point ``(m, f(m))``
        # and be returned in left-to-right order: the DLP lifting helper uses
        # the first line for vertices left of ``m`` and the second for vertices
        # right of it.
        ym = float(cls._f(m))
        k_left = (ym - yl) / (m - lb)
        b_left = yl - k_left * lb
        k_right = (yu - ym) / (ub - m)
        b_right = yu - k_right * ub

        # Estimate the angle of the two linear pieces to avoid large coefficients.
        if abs((k_right - k_left) / (1 - k_right * k_left)) < MIN_DLP_ANGLE:
            k = (yu - yl) / (ub - lb)
            b = yu - k * ub
            aux_lines = np.asarray([[b, *temp1, k, *temp2, -1.0]], dtype=np.float64)
            return aux_lines, None

        aux_lines = np.asarray(
            [
                [b_left, *temp1, k_left, *temp2, -1.0],
                [b_right, *temp1, k_right, *temp2, -1.0],
            ],
            dtype=np.float64,
        )
        aux_point = m

        return aux_lines, aux_point

    @staticmethod
    def _f(x: ndarray | float) -> ndarray | float:
        return elu_np(x)

    @staticmethod
    def _df(x: ndarray | float) -> ndarray | float:
        return delu_np(x)
