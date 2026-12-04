"""LeakyReLU activation hull computation."""

__docformat__ = "restructuredtext"
__all__ = ["LeakyReLUHull"]

from typing import ClassVar

import numpy as np
from numpy import ndarray

from wraact._acthull._relulike import ReLULikeHull
from wraact._constants import LEAKY_RELU_ALPHA
from wraact._functions import dleakyrelu_np, leakyrelu_np


class LeakyReLUHull(ReLULikeHull):
    """Compute LeakyReLU graph constraints from its two affine pieces.

    :param if_cal_single_neuron_constrs: Include coordinate-wise constraints
        derived from input bounds.
    :param if_cal_multi_neuron_constrs: Include joint constraints derived from
        the input polytope.
    :param if_use_double_orders: Repeat joint construction under reversed
        variable order.
    :param dtype_cdd: CDD arithmetic mode: ``"float"`` or ``"fraction"``.
    """

    _lower_constraints: ClassVar[dict[int, ndarray]] = {}

    @classmethod
    def cal_sn_constrs(
        cls,
        lb: ndarray,
        ub: ndarray,
    ) -> ndarray:
        """
        Calculate the single-neuron constraints of the function hull for LeakyReLU.

        This is similar to the ReLU.
        We use *triangle relaxation* to calculate the single-neuron constraints of
        LeakyReLU.

        .. seealso::

            Refer to the paper ???


        :param lb: The lower bounds of the input variables.
        :param ub: The upper bounds of the input variables.
        :return: The single-neuron constraints of the function hull.
        """
        d = lb.shape[0]
        rows: list[ndarray] = []
        for i, (lower, upper) in enumerate(zip(lb, ub, strict=True)):
            x_idx = 1 + i
            y_idx = 1 + d + i
            if lower >= 0.0 or upper <= 0.0:
                slope = 1.0 if lower >= 0.0 else LEAKY_RELU_ALPHA
                equality_row = np.zeros(2 * d + 1, dtype=np.float64)
                equality_row[x_idx] = -slope
                equality_row[y_idx] = 1.0
                rows.extend((equality_row, -equality_row))
            else:
                upper_row = np.zeros(2 * d + 1, dtype=np.float64)
                upper_row[0] = (LEAKY_RELU_ALPHA - 1.0) * lower * upper
                upper_row[x_idx] = upper - LEAKY_RELU_ALPHA * lower
                upper_row[y_idx] = -(upper - lower)

                leaky_row = np.zeros(2 * d + 1, dtype=np.float64)
                leaky_row[x_idx] = -LEAKY_RELU_ALPHA
                leaky_row[y_idx] = 1.0
                identity_row = np.zeros(2 * d + 1, dtype=np.float64)
                identity_row[x_idx] = -1.0
                identity_row[y_idx] = 1.0
                rows.extend((upper_row, leaky_row, identity_row))

        return np.asarray(rows)

    @classmethod
    def _construct_dlp(
        cls, idx: int, dim: int, lb: float, ub: float
    ) -> tuple[ndarray, float | None]:
        temp1, temp2 = [0.0] * idx, [0.0] * (dim - 1)

        if lb >= 0:
            aux_lines = np.asarray([[0.0, *temp1, 1.0, *temp2, -1.0]], dtype=np.float64)
            return aux_lines, None

        if ub <= 0:
            aux_lines = np.asarray(
                [[0.0, *temp1, LEAKY_RELU_ALPHA, *temp2, -1.0]], dtype=np.float64
            )
            return aux_lines, None

        kp1 = LEAKY_RELU_ALPHA
        kp2 = 1.0
        aux_lines = np.asarray(
            [
                [0.0, *temp1, kp1, *temp2, -1.0],
                [0.0, *temp1, kp2, *temp2, -1.0],
            ],
            dtype=np.float64,
        )
        aux_point = 0.0
        return aux_lines, aux_point

    @staticmethod
    def _f(x: ndarray | float) -> ndarray | float:
        return leakyrelu_np(x)

    @staticmethod
    def _df(x: ndarray | float) -> ndarray | float:
        return dleakyrelu_np(x)
