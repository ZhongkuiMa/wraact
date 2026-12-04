"""Single-output MaxPool activation hull computation."""

__docformat__ = "restructuredtext"
__all__ = ["MaxPoolHullDLPWithOneY", "MaxPoolHullWithOneY"]

from typing import ClassVar, Literal

import numpy as np
from numpy import ndarray

from wraact._acthull import MaxPoolHull, MaxPoolHullDLP
from wraact._enums import TopKSelector
from wraact._oney._relulike import ReLULikeHullWithOneY


class _MaxPoolHullWithOneYBase(ReLULikeHullWithOneY):
    """Provide shared single-output MaxPool constraint assembly.

    Please refer to :class:`ReLULikeHullWithOneY` and :class:`MaxPoolHullDLP`
    for details.

    :param dtype_cdd: CDD arithmetic mode: ``"float"`` or ``"fraction"``.
    :param n_output_constraints: Maximum number of ranked output constraints
        to retain.
    :param topk_selector: Ranking rule used to select retained constraints.
    """

    _supports_singleton_sn_shortcut: ClassVar[bool] = False

    def cal_constrs(
        self,
        c: ndarray,
        v: ndarray,
        lb: ndarray | None = None,
        ub: ndarray | None = None,
        dtype_cdd: Literal["float", "fraction"] = "float",
    ) -> tuple[ndarray, Literal["float", "fraction"]]:
        """Compute single-output MaxPool DLP hull constraints.

        :param c: Input constraints. Shape: ``_, d``.
        :param v: Vertices. Shape: ``_, d``.
        :param lb: Lower bounds per dimension.
        :param ub: Upper bounds per dimension.
        :param dtype_cdd: Data type for pycddlib. Default: "float".
        :return: Tuple of (constraints, dtype_cdd).
        """
        return ReLULikeHullWithOneY.cal_constrs(self, c, v, lb, ub, dtype_cdd)

    @classmethod
    def cal_sn_constrs(
        cls,
        lb: ndarray,
        ub: ndarray,
    ) -> ndarray:
        """Compute single-neuron upper bound constraint for MaxPool.

        :param lb: Lower bounds per dimension. Shape: ``d,``.
        :param ub: Upper bounds per dimension. Shape: ``d,``.
        :return: Upper bound constraint. Shape: ``1, d+2``.
        """
        d = lb.shape[0]

        # Upper bounds
        # Reference: Formal Verification of Piece-Wise Linear Feed-Forward Neural
        # Networks, https://arxiv.org/pdf/1705.01320
        # y <= sum(x_i - l_i) + l_max
        c_u = np.zeros((1, d + 2), dtype=np.float64)

        c_u[-1, 0] = np.max(ub)
        c_u[-1, -1] = -1.0

        return c_u


class MaxPoolHullDLPWithOneY(_MaxPoolHullWithOneYBase, MaxPoolHullDLP):
    """Compute DLP MaxPool constraints for one extended output coordinate.

    Please refer to :class:`ReLULikeHullWithOneY` and :class:`MaxPoolHullDLP`
    for details.

    :param dtype_cdd: CDD arithmetic mode: ``"float"`` or ``"fraction"``.
    :param n_output_constraints: Maximum number of ranked output constraints
        to retain.
    :param topk_selector: Ranking rule used to select retained constraints.
    :raises ValueError: If ``n_output_constraints`` is not a positive integer.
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
        """Compute multi-neuron constraints for single-output MaxPool DLP.

        :param c: Input constraints. Shape: ``(_, d)``.
        :param v: Vertices. Shape: ``(_, d)``.
        :param lb: Lower bounds per dimension.
        :param ub: Upper bounds per dimension.
        :param n_output_constrs: Number of output constraints to return.
        :param topk_selector: Constraint ranking policy.
        :return: Top-k DLP constraints. Shape: ``(_, d+1)``.
        """
        c = MaxPoolHullDLP.cal_mn_constrs(c, v, lb, ub)
        return cls._get_topk_constrs(c, n_output_constrs, selector=topk_selector)


class MaxPoolHullWithOneY(_MaxPoolHullWithOneYBase, MaxPoolHull):
    """Compute exact MaxPool constraints for one extended output coordinate.

    Please refer to :class:`ReLULikeHullWithOneY` and :class:`MaxPoolHull` for details.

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
        """Compute exact multi-neuron constraints for single-output MaxPool.

        :param c: Input constraints. Shape: ``(_, d)``.
        :param v: Vertices. Shape: ``(_, d)``.
        :param lb: Lower bounds per dimension.
        :param ub: Upper bounds per dimension.
        :param n_output_constrs: Number of output constraints to return.
        :param topk_selector: Constraint ranking policy.
        :return: Top-k multi-neuron constraints. Shape: ``(_, d+1)``.
        """
        c = MaxPoolHull.cal_mn_constrs(c, v, lb, ub)
        return cls._get_topk_constrs(c, n_output_constrs, selector=topk_selector)
