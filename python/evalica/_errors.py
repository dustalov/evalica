"""The errors and the warnings of every function."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Collection, Hashable, Sequence


class LengthMismatchError(ValueError):
    """The dataset dimensions mismatched."""


class WeightError(ValueError):
    """The weights are negative, not finite, or overflow when summed."""


class ScoresUndefinedError(ValueError):
    """The scores do not exist for the given comparisons."""


class ScoreRangeError(ScoresUndefinedError):
    """The scores do not fit in floating-point numbers."""


class SeparationError(ScoresUndefinedError):
    """
    The scores do not exist because the elements split into groups that never lose to later groups.

    Attributes:
        groups: The groups of elements, each never losing to the groups after it.

    """

    def __init__(self, groups: Sequence[Collection[Hashable]], hint: str) -> None:
        """
        Create and return a new object.

        Args:
            groups: The groups of elements, each never losing to the groups after it.
            hint: The suggested remedy.

        """
        self.groups = [pd.Index(list(group)) for group in groups]
        listing = " > ".join(str(group.tolist()) for group in self.groups)
        super().__init__(f"the scores do not exist because each group never lost to a later one: {listing}; {hint}")


class InsufficientRatingsError(ValueError):
    """Raised when no units have at least 2 ratings."""

    def __init__(self) -> None:
        """Create and return a new object."""
        super().__init__("No units have at least 2 ratings.")


class NoVariationError(ValueError):
    """Raised when the ratings do not vary, so Krippendorff's alpha is undefined."""

    def __init__(self) -> None:
        """Create and return a new object."""
        super().__init__("alpha is undefined because the expected disagreement is zero: the ratings do not vary")


class UnknownDistanceError(ValueError):
    """Raised when an unknown distance metric is specified."""

    def __init__(self, distance: str) -> None:
        """
        Create and return a new object.

        Args:
            distance: The distance metric name.

        """
        super().__init__(f"Unknown distance '{distance}'")


class NonNumericRatingsError(TypeError):
    """Raised when a numeric distance is requested for non-numeric ratings."""

    def __init__(self, distance: str, value: object) -> None:
        """
        Create and return a new object.

        Args:
            distance: The distance metric name.
            value: The first non-numeric rating.

        """
        super().__init__(
            f"The '{distance}' distance requires numeric ratings, got {value!r}; "
            "convert the data first, e.g., with pd.to_numeric",
        )


class UnknownWinnerError(ValueError):
    """Raised when an unknown winner is specified."""

    def __init__(self, message: str = "invalid winner value") -> None:
        """
        Create and return a new object.

        Args:
            message: The error message.

        """
        super().__init__(message)


class ScoreDimensionError(ValueError):
    """Inappropriate dimension given; it should be 1D."""

    def __init__(self, ndim: int) -> None:
        """
        Create and return a new object.

        Args:
            ndim: The given number of dimensions.

        """
        super().__init__(f"scores should be one-dimensional, {ndim} was provided")


class RustExtensionWarning(RuntimeWarning):
    """The Rust extension could not be imported."""


class ConvergenceWarning(RuntimeWarning):
    """An iterative method stopped at its iteration limit before converging."""

    def __init__(self, method: str, limit: int) -> None:
        """
        Create and return a new object.

        Args:
            method: The method name.
            limit: The maximum number of iterations.

        """
        super().__init__(f"{method} did not converge in {limit} iterations; increase limit")
