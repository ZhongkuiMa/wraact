"""Single-output sigmoid activation hull computation."""

__docformat__ = "restructuredtext"
__all__ = ["SigmoidHullWithOneY"]

from wraact._acthull import SigmoidHull
from wraact._oney._sshape import SShapeHullWithOneY


class SigmoidHullWithOneY(SShapeHullWithOneY, SigmoidHull):
    """Compute sigmoid constraints for one extended output coordinate.

    Please refer to the :class:`SShapeHullWithOneY` and :class:`SigmoidHull` for more details.

    :param dtype_cdd: CDD arithmetic mode: ``"float"`` or ``"fraction"``.
    :param n_output_constraints: Maximum number of ranked output constraints
        to retain.
    :param topk_selector: Ranking rule used to select retained constraints.
    """
