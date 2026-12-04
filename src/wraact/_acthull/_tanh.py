"""Tanh activation hull computation."""

__docformat__ = "restructuredtext"
__all__ = ["TanhHull"]

from numpy import ndarray

from wraact._acthull._sshape import SShapeHull
from wraact._functions import dtanh_np, tanh_np


class TanhHull(SShapeHull):
    """Compute hyperbolic-tangent graph constraints over a bounded region.

    Please refer to the :class:`SShapeHull` for more details.

    :param if_cal_single_neuron_constrs: Include coordinate-wise constraints
        derived from input bounds.
    :param if_cal_multi_neuron_constrs: Include joint constraints derived from
        the input polytope.
    :param if_use_double_orders: Repeat joint construction under reversed
        variable order.
    :param dtype_cdd: CDD arithmetic mode: ``"float"`` or ``"fraction"``.
    """

    _OUTPUT_LOWER_BOUND = -1.0
    _OUTPUT_UPPER_BOUND = 1.0

    @staticmethod
    def _get_second_tangent_line(
        x1: float | ndarray, get_big: bool | ndarray
    ) -> tuple[float | ndarray, float | ndarray, float | ndarray]:
        from wraact._tangent_lines import get_second_tangent_line_tanh_np

        return get_second_tangent_line_tanh_np(x1, get_big)  # type: ignore[arg-type,return-value]

    @staticmethod
    def _get_parallel_tangent_line(
        k: float | ndarray, get_big: bool | ndarray
    ) -> tuple[float | ndarray, float | ndarray, float | ndarray]:
        from wraact._tangent_lines import get_parallel_tangent_line_tanh_np

        return get_parallel_tangent_line_tanh_np(k, get_big)  # type: ignore[arg-type,return-value]

    @staticmethod
    def _f(x: ndarray | float) -> ndarray | float:
        return tanh_np(x)

    @staticmethod
    def _df(x: ndarray | float) -> ndarray | float:
        return dtanh_np(x)
