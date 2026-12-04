"""Single-output LeakyReLU activation hull computation."""

__docformat__ = "restructuredtext"
__all__ = ["LeakyReLUHullWithOneY"]

from wraact._acthull import LeakyReLUHull
from wraact._oney._relulike import ReLULikeHullWithOneY


class LeakyReLUHullWithOneY(ReLULikeHullWithOneY, LeakyReLUHull):
    """Compute LeakyReLU constraints for one extended output coordinate.

    Please refer to the :class:`ReLULikeHullWithOneY` and :class:`LeakyReLUHull` for more details.

    :param dtype_cdd: CDD arithmetic mode: ``"float"`` or ``"fraction"``.
    :param n_output_constraints: Maximum number of ranked output constraints
        to retain.
    :param topk_selector: Ranking rule used to select retained constraints.
    """
