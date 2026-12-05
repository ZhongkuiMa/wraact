"""MaxPool activation hull computation."""

__docformat__ = "restructuredtext"
__all__ = ["MaxPoolHull", "MaxPoolHullDLP"]


from typing import ClassVar, Literal

import numpy as np
from numpy import ndarray

from wraact._acthull._relulike import ReLULikeHull
from wraact._constants import TOLERANCE
from wraact._exceptions import DegeneratedError, UnsupportedDomainError


class _MaxPoolHullCommon(ReLULikeHull):
    """Provide constraint assembly and shared exact MaxPool helpers.

    :param if_cal_single_neuron_constrs: Include coordinate-wise constraints
        derived from input bounds.
    :param if_cal_multi_neuron_constrs: Include joint constraints derived from
        the input polytope.
    :param if_use_double_orders: Repeat joint construction under reversed
        variable order.
    :param dtype_cdd: CDD arithmetic mode: ``"float"`` or ``"fraction"``.

    .. tip::

        **Trivial cases of MaxPool function hull**.
        Before calculate the function hull, we can filter some trivial cases of the
        MaxPool function hull. For example, when the lower bound of one input variable
        is larger than the upper bound of all other input variables, the MaxPool is a
        linear function with only outputting the variable having the largest lower
        bound.
        But this method does not filter *all* trivial cases.

        Furthermore, when calculating the function hull, we can filter *all* trivial
        cases based on the vertices of the input polytope. If the largest entry of
        each vertex has the same coordinate, then the MaxPool function hull is a
        trivial case.

        Because we know some input variable will never be the maximum with the given
        input domain, we can reduce some computation by removing these dimension to
        improve the efficiency.

    .. seealso::
        Refer to the paper
        `Formal Verification of Piece-Wise Linear Feed-Forward Neural Networks
        <https://arxiv.org/pdf/1705.01320>`__
        for theoretical proof.

    """

    _supports_singleton_sn_shortcut: ClassVar[bool] = False

    _lower_constraints: ClassVar[dict[int, ndarray]] = {}

    def cal_constrs(
        self,
        c: ndarray,
        v: ndarray,
        lb: ndarray | None,
        ub: ndarray | None,
        dtype_cdd: Literal["float", "fraction"] = "float",
    ) -> tuple[ndarray, Literal["float", "fraction"]]:
        """Compute MaxPool hull constraints.

        :param c: Input constraints in H-representation. Shape: ``n, d``.
        :param v: Vertices of input polytope. Shape: ``m, d``.
        :param lb: Lower bounds per dimension. Shape: ``d-1,``.
        :param ub: Upper bounds per dimension. Shape: ``d-1,``.
        :param dtype_cdd: Data type for pycddlib. Default: "float".
        :return: Tuple of (constraints, dtype_cdd). Constraints shape: (_, d+2).
        """
        d = c.shape[1] - 1
        c = np.array(c, dtype=np.float64)
        lb = np.array(lb, dtype=np.float64)
        ub = np.array(ub, dtype=np.float64)
        cc = np.empty((0, d + 2), dtype=np.float64)

        if self._if_cal_sn_constrs:
            c1 = self.cal_sn_constrs(lb, ub)
            cc = np.vstack((cc, c1))

        if self._if_cal_mn_constrs:
            c2 = self.cal_mn_constrs(c, v, lb, ub)
            cc = np.vstack((cc, c2))

        return cc, dtype_cdd

    @classmethod
    def cal_sn_constrs(
        cls,
        lb: ndarray,
        ub: ndarray,
    ) -> ndarray:
        """
        Calculate the single-neuron constraints for the MaxPool function.

        .. seealso::
            Refer to the paper
            `Formal Verification of Piece-Wise Linear Feed-Forward Neural Networks
            <https://arxiv.org/pdf/1705.01320>`__
            for specific constraints and theoretical proof.

        :param lb: The lower bounds of the input variables.
        :param ub: The upper bounds of the input variables.

        :return: The single-neuron constraints.
        """
        d = lb.shape[0]
        c_u = np.zeros((1, d + 2), dtype=lb.dtype)

        # Upper bound: y <= max(ub)
        c_u[-1, 0] = np.max(ub)
        c_u[-1, -1] = -1.0

        # Lower bound
        # Here we do not remove the redundant constraints consider the trivial case,
        # because there are a few lower constraints. So we decide to keep them.
        if cls._lower_constraints.get(d) is not None:
            c_l = cls._lower_constraints[d]
        else:
            # y >= x_i for all i
            c_l = np.zeros((d, d + 2), dtype=lb.dtype)
            r_idx = np.arange(d)
            c_idx = np.arange(1, d + 1)
            # Lower bounds
            # - x_i + y >= 0
            c_l[r_idx, c_idx] = -1.0
            c_l[r_idx, -1] = 1.0
            c_l.flags.writeable = False
            cls._lower_constraints[d] = c_l

        cc = np.vstack((c_u, c_l))

        return cc

    @staticmethod
    def _handle_case_of_one_vertex(v: np.ndarray) -> np.ndarray | None:
        """Handle the trivial case where the input polytope has only one vertex.

        When there is a single input vertex, the MaxPool output is constant
        (the max of the non-constant coordinates). Returns an equality
        constraint ``y == const``, or ``None`` if the polytope has more
        than one vertex.
        """
        if len(v) != 1:
            return None
        cc = np.zeros((2, v.shape[1] + 1), dtype=v.dtype)
        const = np.max(v[0, 1:])
        # y >= const
        cc[0, 0] = -const
        cc[0, -1] = 1.0
        # y <= const
        cc[1, 0] = const
        cc[1, -1] = -1.0
        return cc

    @staticmethod
    def _handle_case_of_one_piece(v: np.ndarray) -> np.ndarray | None:
        """Handle the trivial case where one dimension always dominates.

        Checks whether a single input coordinate is always the maximum
        across every vertex (including equivalent ties). If so, the
        MaxPool degenerates to a linear identity on that coordinate.
        Returns ``y == x_idx``, or ``None`` if no single coordinate
        dominates.
        """
        row_max = np.max(v[:, 1:], axis=1, keepdims=True)
        # Mask all values that equal to the maximum value.
        mask_max = v[:, 1:] == row_max
        # Check if there is a dimension is always the maximum.
        is_trivial = np.all(mask_max, axis=0)
        if not np.any(is_trivial):
            return None
        idx = np.argmax(is_trivial)

        cc = np.zeros((2, v.shape[1] + 1), dtype=v.dtype)
        # y >= x_idx
        cc[0, idx + 1] = -1.0
        cc[0, -1] = 1.0
        # y <= x_idx
        cc[1, idx + 1] = 1.0
        cc[1, -1] = -1.0
        return cc

    @staticmethod
    def _find_nontrivial_idxs(v: np.ndarray) -> list[int]:
        """Find input coordinates that are uniquely the maximum at any vertex.

        For each vertex, identifies which coordinate achieves the
        maximum value. A vertex where multiple coordinates tie for
        maximum is considered trivial (the MaxPool output does not
        distinguish among the tied coordinates there). Returns the
        column indices of non-trivial maximum coordinates.
        """
        row_max = np.max(v[:, 1:], axis=1, keepdims=True)
        # Mask all values that equal to the maximum value.
        mask_max = v[:, 1:] == row_max
        # If one row has multiple maximum values, the row is a trivial case.
        # Find the row that has only one maximum value.
        # Every vertex may be tied (e.g. [0.5, 1.5]^4 cut by sum(x) >= 4.79); callers
        # handle an empty result.
        mask_nontrivial = np.sum(mask_max, axis=1) == 1
        # Record the column index of the non-trivial maximum value.
        nt_idxs = np.argmax(mask_max[mask_nontrivial], axis=1)
        return nt_idxs

    @staticmethod
    def _f(x: ndarray | float) -> ndarray | float:
        """MaxPool does not define a scalar activation; always raises RuntimeError."""
        raise RuntimeError("This method should not be called.")

    @staticmethod
    def _df(x: ndarray | float) -> ndarray | float:
        """MaxPool does not define a scalar derivative; always raises RuntimeError."""
        raise RuntimeError("This method should not be called.")


class MaxPoolHullDLP(_MaxPoolHullCommon):
    """Compute MaxPool constraints through a two-piece upper envelope.

    The non-negative input coordinates are partitioned into two groups. Each
    affine piece sums the coordinates in one group. The maximum of the two
    pieces therefore dominates every input coordinate and is a sound upper
    envelope of MaxPool. Hull facets derived from that envelope remain valid
    for the concrete MaxPool graph.

    :param if_cal_single_neuron_constrs: Include coordinate-wise constraints
        derived from input bounds.
    :param if_cal_multi_neuron_constrs: Include joint constraints derived from
        the input polytope.
    :param if_use_double_orders: Repeat joint construction under reversed
        variable order.
    :param dtype_cdd: CDD arithmetic mode: ``"float"`` or ``"fraction"``.
    """

    @classmethod
    def cal_mn_constrs(
        cls,
        c: ndarray,
        v: ndarray,
        lb: ndarray | None,
        ub: ndarray | None,
    ) -> ndarray:
        """Compute multi-neuron constraints from a sound DLP envelope.

        :param c: Input constraints in H-representation. Shape: ``(n, d+1)``.
        :param v: Input-polytope vertices. Shape: ``(m, d+1)``.
        :param lb: Lower bounds per input dimension.
        :param ub: Upper bounds per input dimension.
        :return: MaxPool constraints. Shape: ``(_, d+2)``.
        """
        coordinate_values = v[:, 1:]
        if np.any(coordinate_values < 0.0) or (lb is not None and np.any(lb < 0.0)):
            raise UnsupportedDomainError("MaxPoolHullDLP requires a non-negative input polytope.")

        cc = cls._handle_case_of_one_vertex(v)
        if cc is not None:
            return cc
        cc = cls._handle_case_of_one_piece(v)
        if cc is not None:
            return cc

        pieces = cls._construct_dlp(v)
        piece_values = -(pieces[:, :-1] @ v.T)
        active_piece_idxs = np.unique(np.argmax(piece_values, axis=0))
        if len(active_piece_idxs) == 1:
            # The auxiliary envelope is only an upper bound of MaxPool. Even
            # when one piece dominates, only y <= piece is valid for MaxPool.
            return -pieces[active_piece_idxs]

        constr_values = np.maximum(c @ v.T, 0.0)[:, None, :]
        envelope_values = np.max(piece_values, axis=0, keepdims=True)
        piece_gaps = (envelope_values - piece_values)[None, :, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            # Every vertex with a positive gap bounds beta; a 1e-4 cut-off here
            # silently dropped binding vertices and admitted graph points.
            beta = np.where(piece_gaps > 0.0, constr_values / piece_gaps, np.inf)
        beta = np.min(beta, axis=2)
        if np.isinf(np.max(beta)):
            raise DegeneratedError("DLP pieces do not alternate on the input polytope.")

        # Each row may spend its input-facet slack on one auxiliary piece.
        # Combining two independently maximal beta values would spend that
        # slack twice and can exclude concrete graph points.
        # Keep exactly one piece per row: ties at the maximum must not each
        # receive the full beta.
        rows = np.arange(beta.shape[0])
        best = np.argmax(beta, axis=1)
        single = np.zeros_like(beta)
        single[rows, best] = beta[rows, best]

        cc = -(single @ pieces)
        cc[:, :-1] += c
        return cc

    @staticmethod
    def _construct_dlp(v: ndarray) -> ndarray:
        """Build two affine pieces whose maximum dominates MaxPool.

        For a group ``G``, the piece is ``sum(x_i for i in G)``. On the
        required non-negative domain, its difference from any member ``x_j``
        is a sum of non-negative terms. Partitioning every coordinate across
        two groups therefore yields an envelope that dominates ``max(x)``.

        :param v: Input-polytope vertices. Shape: ``(m, d+1)``.
        :return: Rows encoding ``y >= piece``. Shape: ``(2, d+2)``.
        """
        coordinate_values = v[:, 1:]
        widths = np.ptp(coordinate_values, axis=0)
        ordered_idxs = np.argsort(widths, kind="stable")[::-1]
        groups = (ordered_idxs[::2], ordered_idxs[1::2])

        pieces = np.zeros((2, v.shape[1] + 1), dtype=np.float64)
        pieces[:, -1] = 1.0
        for row, group in enumerate(groups):
            pieces[row, group + 1] = -1.0
        return pieces


class MaxPoolHull(_MaxPoolHullCommon):
    """Compute MaxPool graph constraints without the DLP shortcut.

    In this method, we calculate the function hull without constructing a DLP function.

    :param if_cal_single_neuron_constrs: Include coordinate-wise constraints
        derived from input bounds.
    :param if_cal_multi_neuron_constrs: Include joint constraints derived from
        the input polytope.
    :param if_use_double_orders: Repeat joint construction under reversed
        variable order.
    :param dtype_cdd: CDD arithmetic mode: ``"float"`` or ``"fraction"``.

    .. tip::

        **Trivial cases of MaxPool function hull**.
        Before calculate the function hull, we can filter some trivial cases of the
        MaxPool function hull. For example, when the lower bound of one input variable
        is larger than the upper bound of all other input variables, the MaxPool is a
        linear function with only outputting the variable having the largest lower
        bound.
        But this method does not filter *all* trivial cases.

        Furthermore, when calculating the function hull, we can filter *all* trivial
        cases based on the vertices of the input polytope. If the largest entry of
        each vertex has the same coordinate, then the MaxPool function hull is a
        trivial case.

        Because we know some input variable will never be the maximum with the given
        input domain, we can reduce some computation by removing these dimension to
        improve the efficiency.

    .. seealso::
        Refer to the paper
        `Formal Verification of Piece-Wise Linear Feed-Forward Neural Networks
        <https://arxiv.org/pdf/1705.01320>`__
        for theoretical proof.
    """

    @classmethod
    def cal_mn_constrs(
        cls,
        c: ndarray,
        v: ndarray,
        lb: ndarray | None,
        ub: ndarray | None,
    ) -> ndarray:
        """Compute multi-neuron constraints for MaxPool without DLP construction.

        Computes upper constraints directly from the input polytope
        vertices and constraints, handling trivial cases first.

        :param c: Input constraints in H-representation. Shape: ``n, d``.
        :param v: Vertices of input polytope. Shape: ``m, d``.
        :param lb: Lower bounds per dimension.
        :param ub: Upper bounds per dimension.
        :return: Multi-neuron constraints. Shape: ``_, d+2``.
        """
        # This only calculate the upper constraints of the function hull, which are
        # non-trivial constraints.

        # ------------------------ Trivial case ------------------------
        cc = cls._handle_case_of_one_vertex(v)
        if cc is not None:
            return cc
        cc = cls._handle_case_of_one_piece(v)
        if cc is not None:
            return cc

        # ------------------------ Non-trivial case ------------------------
        nt_idxs = cls._find_nontrivial_idxs(v)
        if len(nt_idxs) == 0:
            raise DegeneratedError("All vertices tied — MaxPool has no non-trivial dimension.")
        # Other degenrate cases are handled in the following calculation.
        # Enumerate all vertices and calculate (Ax + b) / (y - x_i) for each vertex.
        # Calculate the Ax + b
        Axb = c @ v.T
        Axb = np.expand_dims(Axb, 1)
        if not np.all(Axb >= -TOLERANCE):
            raise RuntimeError(f"Negative beta.\nAxb={Axb}.")
        Axb = np.maximum(Axb, 0.0)  # Remove tiny negative values

        # Calculate y - x_i
        v_y = np.max(v[:, 1:], 1, keepdims=True)
        yx = v_y - v[:, 1:][:, nt_idxs]
        yx = np.expand_dims(yx.T, 0)

        # Calculate (Ax + b) / (y - x_i)
        with np.errstate(divide="ignore", invalid="ignore"):
            beta = np.where(yx != 0, Axb / yx, np.inf)

        if not np.all(beta >= -TOLERANCE):
            raise RuntimeError(f"Negative beta.\nbeta={beta}.")

        # Find the minimum value of beta for all vertices to maintain the soundness of
        # the function hull.
        beta = np.min(beta, 2)
        if np.isinf(np.max(beta)):
            raise RuntimeError(f"Inf beta.\nbeta={beta}.")

        # Filter the useless constraints.
        # Set the non-largest value to zero
        # Theoretically, there is at most one non-zero beta value, so the following is
        # redundant. But we still do this for numerical stability.
        # That means we only accept one non-zero beta value.
        # Keep exactly one beta per row. Ties at the maximum (common on
        # symmetric polytopes) must not each spend the facet slack, and
        # repeated coordinates in nt_idxs must accumulate, not overwrite.
        rows = np.arange(beta.shape[0])
        best = np.argmax(beta, axis=1)
        beta_max = beta[rows, best]

        # The final constraints are Ax + b - \beta * (y - x_i) >= 0.
        cc = c.copy()
        np.add.at(cc[:, 1:], (rows, nt_idxs[best]), beta_max)
        cc = np.hstack((cc, -beta_max[:, None]))

        return cc

    @classmethod
    def _construct_dlp(cls, *args, **kwargs):
        """Reject the DLP hook on the direct MaxPool implementation."""
        raise RuntimeError("MaxPoolHull does not use a DLP construction.")
