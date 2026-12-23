"""The resamples of the bootstrap, in chunks that fit in memory."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from collections.abc import Iterator

RESAMPLED = 1 << 24
"""The number of counts that a bootstrap holds in memory at once."""


def _steps(n_groups: int, n_rows: int) -> Iterator[tuple[int, int]]:
    """Split the resamples into chunks of (start, size) whose counts fit in memory."""
    step = max(1, RESAMPLED // n_groups)

    for start in range(0, n_rows, step):
        yield start, min(step, n_rows - start)


def _resamples(rng: np.random.Generator, n_groups: int, n_resamples: int) -> Iterator[npt.NDArray[np.int64]]:
    """Draw how many times every resample has each group."""
    for _, size in _steps(n_groups, n_resamples):
        yield rng.multinomial(n_groups, np.full(n_groups, 1 / n_groups), size=size)


def _leave_one_out(n_groups: int) -> Iterator[npt.NDArray[np.int64]]:
    """Leave out each group in turn, as the jackknife does."""
    for start, size in _steps(n_groups, n_groups):
        yield 1 - np.eye(size, n_groups, k=start, dtype=np.int64)
