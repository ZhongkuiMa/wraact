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
        if np.any(lb >= 0) or np.any(ub <= 0):
            raise ValueError(
                "The lower bounds should be negative and the upper bounds should be "
                "positive because we only handle the non-trivial cases for LeakyReLU."
            )

        d = lb.shape[0]
        c = np.zeros((d, 2 * d + 1), dtype=np.float64)

        idx_r = np.arange(d)  # The index of the rows
        idx_x = np.arange(1, d + 1)  # The index of the input variables
        idx_y = np.arange(d + 1, 2 * d + 1)  # The index of the output variables

        # For the upper faces.
        # The output constraints have the form of
        # (alpha - 1) * lb * ub + (ub - alpha * lb) * x
        # - (ub - lb) * y >= 0.

        c[:, 0] = (LEAKY_RELU_ALPHA - 1.0) * lb * ub
        c[idx_r, idx_x] = ub - LEAKY_RELU_ALPHA * lb
        c[idx_r, idx_y] = -(ub - lb)

        # For the lower faces.
        if cls._lower_constraints.get(d) is None:
            # The output constraints have the form of y >= alpha * x
            cu1 = np.zeros((d, 2 * d + 1), dtype=np.float64)
            cu1[idx_r, idx_x] = -LEAKY_RELU_ALPHA
            cu1[idx_r, idx_y] = 1.0

            # The output constraints have the form of y >= u.
            cu2 = np.zeros((d, 2 * d + 1), dtype=np.float64)
            cu2[idx_r, idx_x] = -1.0
            cu2[idx_r, idx_y] = 1.0

            cu = np.vstack((cu1, cu2))
            cu.flags.writeable = False
            cls._lower_constraints[d] = cu
        else:
            cu = cls._lower_constraints[d]

        c = np.vstack((c, cu))

        return c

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
