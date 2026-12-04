"""Custom exceptions for wraact hull computations."""

__docformat__ = "restructuredtext"
__all__ = ["DegeneratedError", "NotConvergedError", "UnsupportedDomainError"]


class DegeneratedError(Exception):
    """Report a polytope that cannot support the requested hull construction.

    The usual case has fewer affinely independent vertices than the ambient
    dimension.

    :param message: Human-readable explanation of the degeneracy.
    """

    def __init__(self, message="The polytope is degenerated."):
        super().__init__(message)

    def __str__(self):
        """Return string representation."""
        return f"{self.__class__.__name__}: {super().__str__()}"


class NotConvergedError(Exception):
    """Report failure of an iterative geometric calculation to converge.

    :param message: Human-readable explanation of the convergence failure.
    """

    def __init__(self, message="The calculation is not converged."):
        super().__init__(message)

    def __str__(self):
        """Return string representation."""
        return f"{self.__class__.__name__}: {super().__str__()}"


class UnsupportedDomainError(Exception):
    """Report a valid domain outside a hull method's declared preconditions.

    :param message: Human-readable explanation of the unsupported domain.
    """
