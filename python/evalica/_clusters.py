"""The effective number of clusters, for the warnings."""

from __future__ import annotations

from collections import Counter

import numpy as np
import numpy.typing as npt
import pandas as pd

ROUNDING = 1e-12
"""A standard error this small, relative to the score, is a rounding error."""


def count_clusters(
    elements: npt.NDArray[np.intp],
    clusters: npt.NDArray[np.intp],
    sizes: npt.NDArray[np.float64],
    amounts: npt.NDArray[np.float64],
    total: int,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """
    Return the number of clusters of every element, and the number of equal ones worth as much, rounded down.

    Every entry adds a positive size and an amount to one cluster of one element, and the score of the element is
    the sum of its amounts over the sum of its sizes. The second number is only for warnings.
    """
    n_clusters = int(np.max(clusters, initial=0)) + 1
    codes, pairs = pd.factorize(elements.astype(np.int64) * n_clusters + clusters.astype(np.int64))
    owners = pairs // n_clusters

    def scaled(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Divide the values of every element by the largest one, which keeps their squares in range."""
        largest = np.zeros(total)
        np.maximum.at(largest, elements, np.abs(values))
        return np.divide(values, largest[elements], out=np.zeros_like(values), where=largest[elements] > 0)

    def summed(values: npt.NDArray[np.integer | np.floating]) -> npt.NDArray[np.float64]:
        """Add up the values of the clusters of every element."""
        return np.bincount(owners, values, total).astype(np.float64)

    sizes, amounts = scaled(sizes), scaled(amounts)
    means = np.bincount(elements, amounts, total) / np.maximum(np.bincount(elements, sizes, total), 1.0)
    residuals = amounts - means[elements] * sizes
    residuals[np.abs(residuals) <= ROUNDING] = 0.0

    # Imbens and Kolesar (2016), doi:10.1162/REST_a_00552, Section 4: the entries of a cluster share one correlation,
    # estimated from the products of their residuals; MacKinnon et al. (2023), doi:10.1016/j.jeconom.2022.04.001,
    # Section 7: the worst case is 1, taken here when the residuals do not vary.
    apart, together = np.bincount(codes, sizes**2), np.bincount(codes, sizes) ** 2
    spread = np.bincount(elements, residuals**2, total)
    varies = spread > 0
    ratio = np.divide(summed(apart), spread, out=np.zeros(total), where=varies)
    observed = np.where(varies[owners], ratio[owners] * np.bincount(codes, residuals) ** 2, together)
    excess = summed(together - apart)
    correlation = np.divide(summed(observed - apart), excess, out=np.zeros(total), where=excess > 0).clip(0, 1)
    added = apart + correlation[owners] * (together - apart)

    # Carter, Schnepel, and Steigerwald (2017), doi:10.1162/REST_a_00639: clusters that add the variances v are worth
    # (sum of v)^2 / (sum of v^2) equal ones; 1e-6 is for rounding errors.
    squares = summed(added**2)
    effective = np.divide(summed(added) ** 2, squares, out=np.zeros(total), where=squares > 0)
    return np.bincount(owners, minlength=total), (effective * (1 + 1e-6)).astype(np.int64)


def count_linking_clusters(
    xs: npt.NDArray[np.intp],
    ys: npt.NDArray[np.intp],
    clusters: npt.NDArray[np.intp],
    connected: npt.NDArray[np.bool_],
    enough: int,
) -> npt.NDArray[np.float64]:
    """
    Return the number of equal clusters worth as much as those that decide the difference of every two elements.

    The difference is that of the least-squares scores from the comparisons, each counted once, with independent
    errors, so the number depends only on who was compared with whom. It is only for warnings. It is infinite for
    elements that are not connected by comparisons, and for all of them when none can be below `enough`.
    """
    n = len(connected)
    counts = np.zeros((n, n))
    np.add.at(counts, (xs, ys), 1.0)
    counts += counts.T
    # Adding a constant to the scores of connected elements changes no difference, and makes the inverse exist.
    inverse = np.linalg.inv(np.diag(counts.sum(axis=1)) - counts + connected)

    # MacKinnon et al. (2023), doi:10.1016/j.jeconom.2022.04.001, Section 7: the leverage of a cluster. By the
    # inequality of Cauchy and Schwarz, it is at least the share of the cluster in the variance of any difference.
    leverages = np.bincount(clusters, inverse[xs, xs] + inverse[ys, ys] - 2.0 * inverse[xs, ys])

    if np.max(leverages, initial=0.0) * enough <= 1.0:
        return np.full((n, n), np.inf)

    pairs = np.minimum(xs, ys) * n + np.maximum(xs, ys)
    order = np.lexsort((pairs, clusters))
    borders = np.flatnonzero(np.diff(clusters[order])) + 1
    kinds = Counter(tuple(cluster.tolist()) for cluster in np.split(pairs[order], borders))
    total, squares = np.zeros((n, n)), np.zeros((n, n))

    # Carter, Schnepel, and Steigerwald (2017), doi:10.1162/REST_a_00639: clusters that add the variances v are worth
    # (sum of v)^2 / (sum of v^2) equal ones.
    for kind, times in kinds.items():
        rows, columns = np.divmod(np.array(kind, dtype=np.intp), n)
        elements = np.flatnonzero(np.bincount(np.concatenate((rows, columns))))
        positions = np.searchsorted(elements, np.concatenate((rows, columns)))
        information = np.zeros((len(elements), len(elements)))
        np.add.at(information, tuple(positions.reshape(2, -1)), -1.0)
        information += information.T
        information -= np.diag(information.sum(axis=1))
        shares = inverse[:, elements] @ information @ inverse[elements]
        own = np.diag(shares)
        added = np.maximum(own[:, np.newaxis] + own - 2.0 * shares, 0.0)
        total += times * added
        squares += times * added**2

    effective = np.full((n, n), np.inf)
    np.divide(total**2, squares, out=effective, where=connected & (squares > 0))
    return effective
