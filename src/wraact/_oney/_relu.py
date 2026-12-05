"""Single-output ReLU activation hull computation."""

__docformat__ = "restructuredtext"
__all__ = ["ReLUHullWithOneY"]

import numpy as np
from numpy import ndarray

from wraact._acthull import ReLUHull
from wraact._enums import TopKSelector
from wraact._oney._relulike import ReLULikeHullWithOneY


class ReLUHullWithOneY(ReLULikeHullWithOneY, ReLUHull):
    """Compute ReLU constraints for one extended output coordinate.

    Please refer to the :class:`ReLULikeHullWithOneY` and :class:`ReLUHull` for more details.

    :param dtype_cdd: CDD arithmetic mode: ``"float"`` or ``"fraction"``.
    :param n_output_constraints: Maximum number of ranked output constraints
        to retain.
    :param topk_selector: Ranking rule used to select retained constraints.
    """

    @classmethod
    def cal_mn_constrs(
        cls,
        c: ndarray,
        v: ndarray,
        lb: ndarray | None = None,
        ub: ndarray | None = None,
        n_output_constrs: int = 1,
        topk_selector: TopKSelector = TopKSelector.BETA_MIN,
    ) -> ndarray:
        """Compute multi-neuron constraints for single-output ReLU.

        Uses the WraLU algorithm on the first input dimension only,
        then selects the top-k constraints.

        :param c: Input constraints. Shape: ``_, d``.
        :param v: Vertices. Shape: ``_, d``.
        :param lb: Lower bounds per dimension.
        :param ub: Upper bounds per dimension.
        :param n_output_constrs: Number of output constraints to return.
        :return: Top-k multi-neuron constraints. Shape: ``_, d+1``.
        """
        v = np.transpose(v)
        # Exact sign classification; see ``ReLUHull.cal_mn_constrs``.
        mask_xp, mask_xn = (v > 0.0), (v < 0.0)
        if not np.any(mask_xp) and not np.any(mask_xn):
            raise ArithmeticError("The vertices should not all positive or all negative.")

        cv = np.matmul(c, v)

        s = (c.shape[0], 1)
        beta1 = np.zeros(s, dtype=np.float64)
        beta2 = np.zeros(s, dtype=np.float64)

        xi_p, xi_n = mask_xp[1], mask_xn[1]

        if np.any(xi_p):
            temp = cv[:, xi_p] / v[1, xi_p]
            beta1[:, 0] = -np.min(temp, axis=1)

        if np.any(xi_n):
            temp = cv[:, xi_n] / v[1, xi_n]
            beta2[:, 0] = np.max(temp, axis=1)

        # Eliminate tiny positive values (in-place, no temp mask allocation)
        np.minimum(beta1, 0.0, out=beta1)
        np.minimum(beta2, 0.0, out=beta2)

        c = np.hstack((c, beta1 + beta2))
        c[:, [1]] -= beta2

        c = cls._get_topk_constrs(c, n_output_constrs, selector=topk_selector)

        return c
