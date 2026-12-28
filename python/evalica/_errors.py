"""
The errors and the warnings of every function.

Each passes its arguments on to `Exception` and builds its message from the attributes, so that it can be pickled.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Collection, Hashable, Sequence

LISTED = 10
"""How many elements a warning names in its message; its attribute has them all."""


def _listing(elements: Sequence[Hashable]) -> str:
    """Return the first elements, and how many more there are."""
    rest = len(elements) - LISTED
    return f"{elements[:LISTED]}{f' and {rest} more' if rest > 0 else ''}"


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
        hint: The suggested remedy.

    """

    def __init__(self, groups: Sequence[Collection[Hashable]], hint: str) -> None:
        """
        Create and return a new object.

        Args:
            groups: The groups of elements, each never losing to the groups after it.
            hint: The suggested remedy.

        """
        super().__init__(groups, hint)
        self.groups = [pd.Index(list(group)) for group in groups]
        self.hint = hint

    def __str__(self) -> str:
        """Return the message."""
        listing = " > ".join(str(group.tolist()) for group in self.groups)
        return f"the scores do not exist because each group never lost to a later one: {listing}; {self.hint}"


class InsufficientDataError(ValueError):
    """There are too few items, units, comparisons, clusters of them, or resamples to compute anything."""


class InsufficientRatingsError(InsufficientDataError):
    """Raised when no units have at least 2 ratings."""

    def __str__(self) -> str:
        """Return the message."""
        return "no unit has two or more ratings"


class NoVariationError(ValueError):
    """Raised when the ratings do not vary, so Krippendorff's alpha is undefined."""

    def __str__(self) -> str:
        """Return the message."""
        return "alpha is undefined because the expected disagreement is zero: the ratings do not vary"


class UnknownDistanceError(ValueError):
    """Raised when an unknown distance metric is specified."""

    def __init__(self, distance: str) -> None:
        """
        Create and return a new object.

        Args:
            distance: The distance metric name.

        """
        super().__init__(distance)
        self.distance = distance

    def __str__(self) -> str:
        """Return the message."""
        return f"unknown distance {self.distance!r}; use nominal, ordinal, interval, ratio or a function"


class NonNumericRatingsError(TypeError):
    """Raised when a distance other than nominal is requested for ratings that are not numbers."""

    def __init__(self, distance: str, value: object) -> None:
        """
        Create and return a new object.

        Args:
            distance: The distance metric name.
            value: The first non-numeric rating.

        """
        super().__init__(distance, value)
        self.distance = distance
        self.value = value

    def __str__(self) -> str:
        """Return the message."""
        hint = " or by numbering the labels in their order" if self.distance == "ordinal" else ""
        return (
            f"the '{self.distance}' distance requires numeric ratings, got {self.value!r}; "
            f"convert the data first, e.g., with pd.to_numeric{hint}"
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
        super().__init__(ndim)
        self.ndim = ndim

    def __str__(self) -> str:
        """Return the message."""
        return f"scores should be one-dimensional, {self.ndim} was provided"


class EvalicaWarning(UserWarning):
    """The base of all the warnings of Evalica."""


class AssumptionWarning(EvalicaWarning):
    """
    The data seem to violate an assumption of the method, so that the intervals can be wrong.

    To fail instead of going on, turn these warnings into errors:

        >>> warnings.simplefilter("error", evalica.AssumptionWarning)
    """


class SmallSampleWarning(AssumptionWarning):
    """
    There are too few independent items, units, or clusters for reliable intervals.

    Attributes:
        count: How many there are; for several elements, the smallest number.
        threshold: How many there should be at least.
        unit: What is counted, such as clusters.
        elements: The elements that have too few, or none when all the data are counted together.

    """

    def __init__(self, count: int, threshold: int, unit: str, elements: Collection[Hashable] = ()) -> None:
        """
        Create and return a new object.

        Args:
            count: How many there are; for several elements, the smallest number.
            threshold: How many there should be at least.
            unit: What is counted, such as clusters.
            elements: The elements that have too few, or none when all the data are counted together.

        """
        super().__init__(count, threshold, unit, elements)
        self.count = count
        self.threshold = threshold
        self.unit = unit
        self.elements = list(elements)

    def __str__(self) -> str:
        """Return the message."""
        elements = f" for {_listing(self.elements)}" if self.elements else ""
        return (
            f"only {self.count} {self.unit}{elements}; with fewer than {self.threshold}, "
            "the intervals can be too narrow"
        )


class FewDisagreementsWarning(AssumptionWarning):
    """
    The raters disagree in too few units for a reliable interval of alpha, or on too few items to test a judge.

    Attributes:
        count: The number of units, of clusters, or of items, where the raters disagree.
        threshold: How many there should be at least.
        unit: What is counted: units, clusters, or items.

    """

    def __init__(self, count: int, threshold: int, unit: str) -> None:
        """
        Create and return a new object.

        Args:
            count: The number of units, of clusters, or of items, where the raters disagree.
            threshold: How many there should be at least.
            unit: What is counted: units, clusters, or items.

        """
        super().__init__(count, threshold, unit)
        self.count = count
        self.threshold = threshold
        self.unit = unit

    def __str__(self) -> str:
        """Return the message."""
        return (
            f"the raters disagree in only {self.count} {self.unit}; with fewer than {self.threshold}, "
            "the result can look more certain than it is"
        )


class OneSidedPairsWarning(AssumptionWarning):
    """
    One element won every comparison of a pair, so that their win rates seem to have no variance.

    Attributes:
        pairs: The pairs, each with the winner first.

    """

    def __init__(self, pairs: Collection[tuple[Hashable, Hashable]]) -> None:
        """
        Create and return a new object.

        Args:
            pairs: The pairs, each with the winner first.

        """
        super().__init__(pairs)
        self.pairs = list(pairs)

    def __str__(self) -> str:
        """Return the message."""
        return (
            f"a win rate of 0 or 1, as in {len(self.pairs)} of the pairs, seems to have no variance, so the intervals "
            "can be far too narrow; consider bradley_terry"
        )


class SelfComparisonWarning(AssumptionWarning):
    """
    Some comparisons are of an element with itself, which says nothing about its rank, so they are left out.

    Attributes:
        count: The number of such comparisons with a positive weight.
        total: The number of all the comparisons with a positive weight.

    """

    def __init__(self, count: int, total: int) -> None:
        """
        Create and return a new object.

        Args:
            count: The number of such comparisons with a positive weight.
            total: The number of all the comparisons with a positive weight.

        """
        super().__init__(count, total)
        self.count = count
        self.total = total

    def __str__(self) -> str:
        """Return the message."""
        return f"{self.count} of {self.total} comparisons are of an element with itself and are left out"


class SkewedDrawsWarning(AssumptionWarning):
    """
    The bootstrap draws of some elements are skewed, so that a t-test can miss differences or find false ones.

    Attributes:
        elements: The elements with skewed draws.

    """

    def __init__(self, elements: Collection[Hashable]) -> None:
        """
        Create and return a new object.

        Args:
            elements: The elements with skewed draws.

        """
        super().__init__(elements)
        self.elements = list(elements)

    def __str__(self) -> str:
        """Return the message."""
        return (
            f"the draws of {_listing(self.elements)} are skewed, so the t-tests of the ranks can be wrong; "
            "use a scale where they are about symmetric, such as logarithms"
        )


class UnevenComparisonsWarning(AssumptionWarning):
    """
    Some elements were compared much less often than another, and the scores grow with the number of comparisons.

    Attributes:
        most: The element with the most comparisons, counted by their weights.
        elements: The elements with less than half as many.

    """

    def __init__(self, most: Hashable, elements: Collection[Hashable]) -> None:
        """
        Create and return a new object.

        Args:
            most: The element with the most comparisons, counted by their weights.
            elements: The elements with less than half as many.

        """
        super().__init__(most, elements)
        self.most = most
        self.elements = list(elements)

    def __str__(self) -> str:
        """Return the message."""
        return (
            f"compared less than half as often as {self.most!r}: {_listing(self.elements)}; "
            "the scores grow with the number of comparisons, so consider bradley_terry"
        )


class ZeroWidthWarning(AssumptionWarning):
    """
    The data do not vary, so the interval has no width, which does not mean certainty.

    Attributes:
        reason: Why the interval has no width.
        elements: The elements whose intervals have no width, or none for alpha.

    """

    def __init__(self, reason: str, elements: Collection[Hashable] = ()) -> None:
        """
        Create and return a new object.

        Args:
            reason: Why the interval has no width.
            elements: The elements whose intervals have no width, or none for alpha.

        """
        super().__init__(reason, elements)
        self.reason = reason
        self.elements = list(elements)

    def __str__(self) -> str:
        """Return the message."""
        if self.elements:
            return (
                f"the intervals of {_listing(self.elements)} have no width, which does not mean that their scores "
                f"are certain: {self.reason}"
            )

        return f"the interval has no width, which does not mean that alpha is certain: {self.reason}"


class FewDrawsWarning(EvalicaWarning):
    """
    There are too few bootstrap draws for reliable intervals.

    Attributes:
        count: The number of draws of the element with the fewest.
        threshold: How many there should be at least.
        elements: The elements with too few draws.

    """

    def __init__(self, count: int, threshold: int, elements: Collection[Hashable]) -> None:
        """
        Create and return a new object.

        Args:
            count: The number of draws of the element with the fewest.
            threshold: How many there should be at least.
            elements: The elements with too few draws.

        """
        super().__init__(count, threshold, elements)
        self.count = count
        self.threshold = threshold
        self.elements = list(elements)

    def __str__(self) -> str:
        """Return the message."""
        return (
            f"only {self.count} draws for {_listing(self.elements)}; with fewer than {self.threshold}, "
            "the intervals can be too narrow"
        )


class UndefinedResamplesWarning(EvalicaWarning):
    """
    Some resamples of the bootstrap have no estimate and are left out.

    Attributes:
        count: The number of such resamples.
        total: The number of all the resamples.
        estimate: What they do not have: scores or an alpha.

    """

    def __init__(self, count: int, total: int, estimate: str) -> None:
        """
        Create and return a new object.

        Args:
            count: The number of such resamples.
            total: The number of all the resamples.
            estimate: What they do not have: scores or an alpha.

        """
        super().__init__(count, total, estimate)
        self.count = count
        self.total = total
        self.estimate = estimate

    def __str__(self) -> str:
        """Return the message."""
        return (
            f"{self.count} of {self.total} resamples have no {self.estimate} and are left out, "
            "which can narrow the intervals"
        )


class RustExtensionWarning(EvalicaWarning, RuntimeWarning):
    """The Rust extension could not be imported."""


class ConvergenceWarning(EvalicaWarning, RuntimeWarning):
    """
    An iterative method stopped at its iteration limit before converging.

    Attributes:
        method: The method name.
        limit: The maximum number of iterations.

    """

    def __init__(self, method: str, limit: int) -> None:
        """
        Create and return a new object.

        Args:
            method: The method name.
            limit: The maximum number of iterations.

        """
        super().__init__(method, limit)
        self.method = method
        self.limit = limit

    def __str__(self) -> str:
        """Return the message."""
        return f"{self.method} did not converge in {self.limit} iterations; increase limit"
