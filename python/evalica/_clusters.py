"""The number of clusters that decide the uncertainty of a score."""

from __future__ import annotations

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
    Return the number of clusters of every element, and the number of equal ones worth as much, but at least 2.

    Every entry adds a positive size and an amount to one cluster of one element, and the score of the element is
    the sum of its amounts over the sum of its sizes.
    """
    n_clusters = int(np.max(clusters, initial=0)) + 1
    codes, pairs = pd.factorize(elements.astype(np.int64) * n_clusters + clusters.astype(np.int64))
    owners = pairs // n_clusters

    def scaled(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        # A common factor of the values of an element changes nothing but keeps their squares in range.
        largest = np.zeros(total)
        np.maximum.at(largest, elements, np.abs(values))
        return np.divide(values, largest[elements], out=np.zeros_like(values), where=largest[elements] > 0)

    sizes, amounts = scaled(sizes), scaled(amounts)
    means = np.bincount(elements, amounts, total) / np.maximum(np.bincount(elements, sizes, total), 1.0)
    residuals = amounts - means[elements] * sizes
    residuals[np.abs(residuals) <= ROUNDING] = 0.0

    # Residuals that do not vary say nothing about the correlation, so it is taken as perfect.
    spread = np.bincount(elements, residuals**2, total)
    varies = spread > 0
    ratio = np.divide(np.bincount(elements, sizes**2, total), spread, out=np.zeros(total), where=varies)
    apart, together = np.bincount(codes, sizes**2), np.bincount(codes, sizes) ** 2
    observed = np.where(varies[owners], ratio[owners] * np.bincount(codes, residuals) ** 2, together)

    terms = (apart, together, observed, apart**2, apart * together, together**2)
    sums = [np.bincount(owners, term, total).astype(np.float64) for term in terms]
    return np.bincount(owners, minlength=total), effective_number(*sums)


def effective_number(
    apart: npt.NDArray[np.float64],
    together: npt.NDArray[np.float64],
    observed: npt.NDArray[np.float64],
    apart_apart: npt.NDArray[np.float64],
    apart_together: npt.NDArray[np.float64],
    together_together: npt.NDArray[np.float64],
) -> npt.NDArray[np.int64]:
    """
    Return the number of equal clusters worth as much as the given ones, rounded down, but at least 2.

    The arguments are sums over the clusters of the variance that a cluster would add if its entries were independent,
    if they were perfectly correlated, and as observed, and of the squares and the product of the first two.
    """
    # Imbens and Kolesar (2016), doi:10.1162/REST_a_00552, Section 4: the entries of a cluster share one correlation,
    # estimated from the products of their residuals.
    excess = together - apart
    correlation = np.divide(observed - apart, excess, out=np.zeros(excess.shape), where=excess > 0).clip(0, 1)
    total = apart + correlation * excess
    squares = (
        (1 - correlation) ** 2 * apart_apart
        + 2 * correlation * (1 - correlation) * apart_together
        + correlation**2 * together_together
    )
    # Carter, Schnepel, and Steigerwald (2017), doi:10.1162/REST_a_00639: clusters that add the variances v are worth
    # (sum of v)^2 / (sum of v^2) equal ones; 1e-6 is for rounding errors.
    effective = np.divide(total**2, squares, out=np.zeros(total.shape), where=squares > 0)
    number: npt.NDArray[np.int64] = np.maximum((effective * (1 + 1e-6)).astype(np.int64), 2)
    return number
