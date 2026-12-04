"""Single-output ELU activation hull computation."""

__docformat__ = "restructuredtext"
__all__ = ["ELUHullWithOneY"]

from wraact._acthull import ELUHull
from wraact._oney._relulike import ReLULikeHullWithOneY


class ELUHullWithOneY(ReLULikeHullWithOneY, ELUHull):
    """Compute ELU constraints for one extended output coordinate.

    Please refer to the :class:`ReLULikeHullWithOneY` and :class:`ELUHull` for more details.

    :param dtype_cdd: CDD arithmetic mode: ``"float"`` or ``"fraction"``.
    :param n_output_constraints: Maximum number of ranked output constraints
        to retain.
    :param topk_selector: Ranking rule used to select retained constraints.
    """
