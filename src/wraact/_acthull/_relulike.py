"""Base class for ReLU-like activation hull computation.

This module provides the base class for computing convex hulls of piecewise
linear activation functions like ReLU, LeakyReLU, and ELU.
"""

__docformat__ = "restructuredtext"
__all__ = ["ReLULikeHull"]

from abc import ABC, abstractmethod
from typing import ClassVar, Literal

import numpy as np
from numpy import ndarray

from wraact._acthull._act import ActHull
from wraact._acthull._utils import cal_mn_constrs_with_one_y_dlp


class ReLULikeHull(ActHull, ABC):
    """Provide DLP hull construction for activations with a kink at zero.

    ReLU-like functions are piecewise linear with a kink at zero. This class
    provides methods for computing tight convex hull constraints using
    Double Linear Programming (DLP) techniques.

    :param if_cal_single_neuron_constrs: Include coordinate-wise constraints
        derived from input bounds.
    :param if_cal_multi_neuron_constrs: Include joint constraints derived from
        the input polytope.
    :param if_use_double_orders: Repeat joint construction under reversed
        variable order.
    :param dtype_cdd: CDD arithmetic mode: ``"float"`` or ``"fraction"``.
    """

    _supports_singleton_sn_shortcut: ClassVar[bool] = True

    def cal_constrs(
        self,
        c: ndarray,
        v: ndarray,
        lb: ndarray | None,
        ub: ndarray | None,
        dtype_cdd: Literal["float", "fraction"] = "float",
    ) -> tuple[ndarray, Literal["float", "fraction"]]:
        """Compute hull constraints combining single and multi-neuron constraints.

        :param c: Input constraints in H-representation. Shape: ``n, d``.
        :param v: Vertices of input polytope. Shape: ``m, d``.
        :param lb: Lower bounds per dimension. Shape: ``d-1,``.
        :param ub: Upper bounds per dimension. Shape: ``d-1,``.
        :param dtype_cdd: Data type for CDD library. Default: "float".
        :return: Tuple of (constraints, dtype) where constraints has
            shape (_, 2*d-1).
        """
        d = c.shape[1] - 1
        c = np.array(c, dtype=np.float64)
        lb = np.array(lb, dtype=np.float64)
        ub = np.array(ub, dtype=np.float64)
        cc = np.empty((0, 1 + 2 * d), dtype=np.float64)

        if self._if_cal_sn_constrs:
            c1 = self.cal_sn_constrs(lb, ub)
            cc = np.vstack((cc, c1))

        if self._if_cal_mn_constrs:
            c2 = self.cal_mn_constrs(c, v, lb, ub)
            cc = np.vstack((cc, c2))

        return cc, dtype_cdd

    @classmethod
    def cal_mn_constrs(
        cls,
        c: ndarray,
        v: ndarray,
        lb: ndarray | None,
        ub: ndarray | None,
    ) -> ndarray:
        """Compute multi-neuron constraints using DLP.

        Iteratively applies DLP to each output dimension to generate
        tight multi-neuron constraints.

        :param c: Input constraints in H-representation. Shape: ``n, d``.
        :param v: Vertices of input polytope. Shape: ``m, d``.
        :param lb: Lower bounds per dimension. Shape: ``d-1,``.
        :param ub: Upper bounds per dimension. Shape: ``d-1,``.
        :return: Multi-neuron constraints. Shape: ``_, 2*d-1``.
        """
        d = c.shape[1] - 1
        # Type assertion: lb and ub are expected to be ndarrays if this code path is reached
        lb_arr: ndarray = lb  # type: ignore[assignment]
        ub_arr: ndarray = ub  # type: ignore[assignment]

        for i in range(d):
            lines, point = cls._construct_dlp(i, d, lb_arr[i], ub_arr[i])
            c, v = cal_mn_constrs_with_one_y_dlp(i, c, v, lines, point, is_convex=True)

        return c

    @classmethod
    @abstractmethod
    def _construct_dlp(cls, *args, **kwargs):
        pass
