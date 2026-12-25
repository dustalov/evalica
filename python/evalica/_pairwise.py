"""The Python reference of the pairwise methods."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from scipy.special import expit

from ._clusters import ROUNDING, effective_number
from ._errors import InsufficientDataError, LengthMismatchError, ScoreRangeError, WeightError
from ._inputs import Winner, _check_non_negative

SCORES_OUT_OF_RANGE = "the scores do not fit in floating-point numbers; use bradley_terry with smoothing > 0"
"""The message of the error raised when the scores overflow or vanish."""

SCORES_NOT_UNIQUE = "the comparisons do not determine the scores of pagerank with this damping; use a smaller one"
"""The message of the error raised when the elements split into groups that PageRank cannot compare."""

WEAK_LINK = 1e-5
"""The smallest share of the comparisons of a group of elements that must be with the other elements.

The iterations of `bradley_terry` and `newman` move the scores of a group by about this share per cycle,
so with less, they stop at the default tolerance of 1e-6 before the group gets to its place."""

LARGEST_INVERSE = 1e7
"""The largest entry of the inverse of an information matrix with a unit diagonal; its square times the machine
epsilon bounds the relative rounding error of the covariance, here by 2%."""

if TYPE_CHECKING:
    from collections.abc import Collection, Sized


def pairwise_scores(scores: npt.NDArray[np.floating]) -> npt.NDArray[np.float64]:
    """Return the probability that the row element beats the column element, for every pair of scores."""
    if not scores.size:
        return np.zeros((0, 0))

    if not (np.isfinite(scores).all() and (scores > 0).all()):
        msg = "scores must be finite and positive"
        raise ValueError(msg)

    x = scores[:, np.newaxis].astype(np.float64)
    y = scores[np.newaxis, :].astype(np.float64)
    m = np.maximum(x, y)
    pairwise: npt.NDArray[np.float64] = (x / m) / ((x / m) + (y / m))

    return pairwise


def _check_lengths(xs: Sized, *rest: Sized) -> None:
    length = len(xs)

    for collection in rest:
        if len(collection) != length:
            raise LengthMismatchError


def matrices(
    xs: Collection[int],
    ys: Collection[int],
    winners: Collection[Winner],
    weights: Collection[float],
    total: int,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return the matrices of wins and of ties; the row element won against the column element."""
    _check_lengths(xs, ys, winners, weights)

    xs_array = np.asarray(xs, dtype=np.intp)
    ys_array = np.asarray(ys, dtype=np.intp)
    winners_array = np.asarray(winners)
    weights_array = np.asarray(weights, dtype=np.float64)

    x_wins = winners_array == Winner.X
    draws = winners_array == Winner.Draw
    wins = ~draws

    win_matrix = np.zeros((total, total), dtype=np.float64)
    tie_matrix = np.zeros((total, total), dtype=np.float64)

    with np.errstate(all="ignore"):
        winners_indices = np.where(x_wins, xs_array, ys_array)[wins]
        losers_indices = np.where(x_wins, ys_array, xs_array)[wins]
        np.add.at(win_matrix, (winners_indices, losers_indices), weights_array[wins])

        left = np.column_stack((xs_array, ys_array))[draws].ravel()
        right = np.column_stack((ys_array, xs_array))[draws].ravel()
        np.add.at(tie_matrix, (left, right), np.repeat(weights_array[draws], 2))

    return win_matrix, tie_matrix


def compared(
    xs: npt.NDArray[np.uintp],
    ys: npt.NDArray[np.uintp],
    winners: npt.NDArray[np.uint8],
    weights: npt.NDArray[np.float64],
    total: int,
    win_weight: float,
    tie_weight: float,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
    """Return the weighted wins and ties of the elements that were compared, and which elements those are."""
    win_matrix, tie_matrix = matrices(xs, ys, winners, weights, total)

    np.fill_diagonal(win_matrix, val=0.0)
    np.fill_diagonal(tie_matrix, val=0.0)

    with np.errstate(over="ignore", invalid="ignore"):
        win_matrix = win_weight * win_matrix
        tie_matrix = tie_weight * tie_matrix

        edges = (win_matrix > 0) | (tie_matrix > 0)
        present: npt.NDArray[np.bool_] = np.any(edges, axis=0) | np.any(edges, axis=1)

        win_matrix = win_matrix[np.ix_(present, present)]
        tie_matrix = tie_matrix[np.ix_(present, present)]
        matrix = win_matrix + tie_matrix
        finite = np.isfinite(matrix.sum(axis=0)).all() and np.isfinite(matrix.sum(axis=1)).all()

    if not finite:
        msg = "weights overflow when summed"
        raise WeightError(msg)

    return win_matrix, tie_matrix, present


def separation(matrix: npt.NDArray[np.floating]) -> list[list[int]]:
    """Return the groups of elements that never lose to the groups after them; the scores exist with one group."""
    n = len(matrix)
    # Warshall (1962), A Theorem on Boolean Matrices: reach[i, j] when j can be reached from i.
    reach = np.eye(n, dtype=np.bool_) | (matrix > 0)

    for k in range(n):
        reach |= reach[:, [k]] & reach[[k], :]

    leaders = [int(np.argmax(reach[i] & reach[:, i])) for i in range(n)]
    heads = [i for i in range(n) if leaders[i] == i]
    order = sorted(heads, key=lambda head: (-int(reach[head, heads].sum()), head))

    return [[i for i in range(n) if leaders[i] == head] for head in order]


def tie_parameter_exists(
    win_matrix: npt.NDArray[np.floating],
    tie_matrix: npt.NDArray[np.floating],
) -> bool:
    """
    Return whether some cycle of results has more wins than ties, so the tie parameter of tied elements is finite.

    A cycle follows a win from the winner to the loser and a tie either way.
    """
    if np.any((win_matrix > 0) & (win_matrix.T > 0)):
        return True

    # Albert and Anderson (1984), doi:10.1093/biomet/71.1.1: the estimate is finite unless some direction makes no
    # result less likely. In Davidson's model, it raises log v by 1, keeps the log-scores of tied elements within 2,
    # and puts every winner at least 2 above the loser; Bellman (1958), doi:10.1090/qam/102435, finds such log-scores
    # unless a cycle of these limits is negative.
    limits = np.where(win_matrix > 0, -2.0, np.where(tie_matrix > 0, 2.0, np.inf))
    distances = np.zeros(len(limits))

    for _ in range(len(limits)):
        shorter = np.minimum(distances, np.min(distances[:, np.newaxis] + limits, axis=0))

        if np.array_equal(shorter, distances):
            return False

        distances = shorter

    return True


def weakly_linked(matrix: npt.NDArray[np.floating], smoothing: float) -> list[list[int]]:
    """
    Return the groups of elements that were hardly compared with each other; the scores can be found with one group.

    The smoothing counts as comparisons of every element with one more element.
    """
    n = len(matrix)
    links = np.pad(matrix + matrix.T, (0, 1), constant_values=smoothing)
    links[n, n] = 0.0
    volumes = links.sum(axis=1)
    members = [[i] for i in range(n + 1)]
    groups = []

    # Kannan, Vempala, and Vetta (2004), doi:10.1145/990308.990313: the conductance of a group is the share
    # of its comparisons that are with the others. The smallest group joins the one it was compared with most.
    for _ in range(n + 1):
        smallest = int(np.argmin(volumes))
        volume, link = volumes[smallest], links[smallest].copy()
        volumes[smallest] = np.inf
        links[smallest] = links[:, smallest] = 0.0

        if link.sum() > WEAK_LINK * volume:
            closest = int(np.argmax(link))
            link[closest] = 0.0
            links[closest] += link
            links[:, closest] += link
            volumes[closest] += volume
            members[closest] += members[smallest]
        else:
            groups.append(sorted(i for i in members[smallest] if i < n))

    return sorted(group for group in groups if group)


def counting(matrix: npt.NDArray[np.floating]) -> npt.NDArray[np.float64]:
    """Return the sum of the wins of every element."""
    scores: npt.NDArray[np.float64] = matrix.sum(axis=1).astype(np.float64, copy=False)
    return scores


def win_rates(matrix: npt.NDArray[np.floating]) -> npt.NDArray[np.float64]:
    """Return the share of the comparisons that the row element won against the column one, or 0 without any."""
    largest = np.maximum(matrix, matrix.T)
    wins = np.divide(matrix, largest, out=np.zeros(matrix.shape), where=largest > 0)

    rates: npt.NDArray[np.float64] = np.divide(wins, wins + wins.T, out=np.zeros(matrix.shape), where=largest > 0)

    return rates


def average_win_rate(matrix: npt.NDArray[np.floating]) -> npt.NDArray[np.float64]:
    """Return the mean win rate of every element over its opponents."""
    # LMSYS Chatbot Arena notebook: the mean of the win fractions against every opponent met.
    rates = win_rates(matrix)
    played = rates + rates.T > 0
    opponents = played.sum(axis=1)
    scores: npt.NDArray[np.float64] = np.zeros(len(matrix))

    np.divide(rates.sum(axis=1), opponents, out=scores, where=opponents > 0)

    return scores


def bradley_terry(
    matrix: npt.NDArray[np.floating],
    smoothing: float,
    tolerance: float,
    limit: int,
) -> tuple[npt.NDArray[np.float64], int, bool]:
    """Return the Bradley-Terry scores, the number of iterations, and whether they converged."""
    scores = np.ones(matrix.shape[0])

    converged, iterations = False, 0

    if not matrix.size:
        return scores, iterations, True

    scores_new = scores.copy()

    with np.errstate(all="ignore"):
        while not converged and iterations < limit:
            iterations += 1

            # Newman (2023), Eq. (12), one score at a time; smoothing as alpha in choix's mm_pairwise.
            for i in range(matrix.shape[0]):
                sums = scores_new[i] + scores_new

                numerator = np.sum(matrix[i] * scores_new / sums)
                denominator = np.sum(matrix[:, i] / sums)

                scores_new[i] = (numerator + smoothing) / (denominator + smoothing)

            if not (np.isfinite(scores_new).all() and (scores_new > 0).all()):
                raise ScoreRangeError(SCORES_OUT_OF_RANGE)

            scores_new /= np.mean(scores_new) if smoothing > 0 else np.exp(np.mean(np.log(scores_new)))

            # The intervals and the ranks come from the log-scores, so a small score must settle as well as a large one.
            converged = bool(np.max(np.abs(np.log(scores_new / scores))) < tolerance)

            scores[:] = scores_new

    if smoothing > 0:
        scores /= np.exp(np.mean(np.log(scores)))

    return scores, iterations, converged


def newman(
    win_matrix: npt.NDArray[np.floating],
    tie_matrix: npt.NDArray[np.floating],
    v: float,
    tolerance: float,
    limit: int,
) -> tuple[npt.NDArray[np.float64], float, int, bool]:
    """Return Newman's scores, the tie parameter, the number of iterations, and whether they converged."""
    win_tie_half = win_matrix + tie_matrix / 2

    scores = np.ones(win_matrix.shape[0])

    converged, iterations = False, 0

    if not win_matrix.size and not tie_matrix.size:
        return scores, v, iterations, True

    with np.errstate(all="ignore"):
        while not converged and iterations < limit:
            iterations += 1

            scores_old, v_old = scores.copy(), v

            loss_share = 1 / (1 + v)
            tie_share = 1 - loss_share

            # Newman (2023), Eq. (38), updating each score in turn as Section 6 recommends.
            for i in range(scores.size):
                sqrt_scores = np.sqrt(scores)
                sqrt_scores_outer = sqrt_scores * sqrt_scores[i]
                sum_scores = scores + scores[i]
                common_denominator = loss_share * sum_scores + 2 * tie_share * sqrt_scores_outer

                score_numerator = np.sum(
                    win_tie_half[i] * (loss_share * scores + tie_share * sqrt_scores_outer) / common_denominator,
                )
                score_denominator = np.sum(
                    win_tie_half[:, i] * (loss_share + tie_share * (sqrt_scores / sqrt_scores[i])) / common_denominator,
                )
                scores[i] = score_numerator / score_denominator

                if not (np.isfinite(scores[i]) and scores[i] > 0):
                    raise ScoreRangeError(SCORES_OUT_OF_RANGE)

            # Newman (2023), Section 2: the geometric mean of the scores is 1.
            scores /= np.exp(np.mean(np.log(scores)))

            # Newman (2023), Eq. (40), applied once per cycle on the updated scores.
            sqrt_scores = np.sqrt(scores)
            sqrt_scores_outer = np.outer(sqrt_scores, sqrt_scores)
            sum_scores = np.add.outer(scores, scores)
            common_denominator = loss_share * sum_scores + 2 * tie_share * sqrt_scores_outer

            v_numerator = np.sum(tie_matrix * sum_scores / common_denominator) / 2
            v_denominator = np.sum(win_matrix * sqrt_scores_outer / common_denominator) * 2
            v = float(v_numerator / v_denominator)

            # The intervals and the ranks come from the log-scores, so a small score must settle as well as a large one.
            settled = np.max(np.abs(np.log(scores / scores_old))) < tolerance
            converged = bool(settled and abs(v - v_old) <= tolerance * v)

    return scores, v, iterations, converged


def _check_elo(
    weights: npt.NDArray[np.float64],
    initial: float,
    base: float,
    scale: float,
    k: float,
    win_weight: float,
    tie_weight: float,
) -> None:
    for name, value in (("initial", initial), ("k", k)):
        if not np.isfinite(value):
            msg = f"{name} must be finite"
            raise ValueError(msg)

    _check_non_negative(win_weight=win_weight, tie_weight=tie_weight)

    if not (np.isfinite(base) and base > 0):
        msg = "base must be finite and positive"
        raise ValueError(msg)

    if not (np.isfinite(scale) and scale != 0):
        msg = "scale must be finite and non-zero"
        raise ValueError(msg)

    points = max(abs(win_weight), abs(tie_weight)) + 1.0
    bound = 0.0

    with np.errstate(over="ignore"):
        for weight in weights:
            bound += weight * points

        fits = np.isfinite(bound) and np.isfinite(abs(initial) + abs(k) * bound)

    if not fits:
        msg = "weights overflow when summed"
        raise WeightError(msg)


def elo(
    xs: Collection[int],
    ys: Collection[int],
    winners: Collection[Winner],
    weights: Collection[float],
    total: int,
    initial: float,
    base: float,
    scale: float,
    k: float,
    win_weight: float,
    tie_weight: float,
) -> npt.NDArray[np.float64]:
    """Return the Elo ratings after all the comparisons in their order."""
    _check_lengths(xs, ys, winners, weights)
    weights = np.asarray(weights, dtype=np.float64)
    _check_elo(weights, initial, base, scale, k, win_weight, tie_weight)

    scores = np.full(total, initial, dtype=np.float64)

    with np.errstate(over="ignore"):
        for x, y, w, weight in zip(xs, ys, winners, weights, strict=True):
            if x == y:
                continue

            # Elo (1978): logistic expected score; the rating moves by k times actual minus expected.
            expected_x = 1.0 / (1.0 + np.power(base, (scores[y] - scores[x]) / scale))
            expected_y = 1.0 / (1.0 + np.power(base, (scores[x] - scores[y]) / scale))

            scored_x, scored_y = 0.0, 0.0

            if w == Winner.X:
                scored_x = weight * win_weight
            elif w == Winner.Y:
                scored_y = weight * win_weight
            elif w == Winner.Draw:
                scored_x = scored_y = weight * tie_weight

            scores[x] += k * (scored_x - weight * expected_x)
            scores[y] += k * (scored_y - weight * expected_y)

    return scores


def power_method(
    matrix: npt.NDArray[np.floating],
    tolerance: float,
    limit: int,
    *,
    shift: bool,
) -> tuple[npt.NDArray[np.float64], int, bool]:
    """Return the leading eigenvector, the number of iterations, and whether it converged; `shift` adds I."""
    if not matrix.size:
        return np.zeros(0), 0, True

    n = matrix.shape[0]

    scores = np.ones(n) / n
    scores_new = scores.copy()

    converged, iterations = False, 0

    while not converged and iterations < limit:
        iterations += 1

        scores_new[:] = matrix @ scores

        if shift:
            scores_new += scores
        scores_new /= np.linalg.norm(scores_new) or 1

        converged = bool(np.linalg.norm(scores_new - scores) < tolerance)

        scores[:] = scores_new

    return scores.astype(np.float64, copy=False), iterations, converged


def eigen(
    matrix: npt.NDArray[np.floating],
    tolerance: float,
    limit: int,
) -> tuple[npt.NDArray[np.float64], int, bool]:
    """Return the eigenvector scores, the number of iterations, and whether they converged."""
    # Bonacich (1987): the scores are the leading eigenvector of the matrix of wins.
    # Meyer (2000), Section 8.3: A + I is primitive when A is irreducible, so the power method converges.
    return power_method(matrix, tolerance, limit, shift=True)


def pagerank_matrix(
    matrix: npt.NDArray[np.floating],
    damping: float,
) -> npt.NDArray[np.float64]:
    """Return the Google matrix of the wins, whose columns sum to 1."""
    if not matrix.size:
        return np.zeros(0)

    p = 1 / int(matrix.shape[0])

    _matrix = matrix.astype(np.float64).T

    # Brin and Page (1998), Section 2.1.1; dangling elements spread evenly, Langville and Meyer (2006), Section 4.5.
    _matrix[_matrix.sum(axis=1) == 0] = p
    _matrix /= _matrix.sum(axis=1, keepdims=True)

    return (damping * _matrix + (1 - damping) * p).T


def pagerank(
    matrix: npt.NDArray[np.floating],
    damping: float,
    tolerance: float,
    limit: int,
) -> tuple[npt.NDArray[np.float64], int, bool]:
    """Return the PageRank scores, the number of iterations, and whether they converged."""
    _matrix = pagerank_matrix(matrix, damping)

    # Langville and Meyer (2006), Section 4.5: the Google matrix is primitive when damping < 1.
    scores, iterations, converged = power_method(_matrix, tolerance, limit, shift=False)
    scores /= scores.sum()

    return scores, iterations, converged


def _rescaled(laplacian: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """
    Fix one element of a weighted Laplacian, make its diagonal a unit one, and return the factors of the rows.

    The Laplacian changes in place; its diagonal follows from the other entries.
    """
    diagonal = -laplacian.sum(axis=1)

    if not (diagonal > 0).all():
        raise ScoreRangeError(SCORES_OUT_OF_RANGE)

    # Only the differences of the log-scores are identified, so that of the element with the most information is 0;
    # Higham (2002), Section 7.3, doi:10.1137/1.9780898718027: a unit diagonal makes the inverse accurate.
    rescale: npt.NDArray[np.float64] = 1 / np.sqrt(diagonal)
    rescale[np.argmax(diagonal)] = 0.0
    laplacian *= rescale[:, np.newaxis]
    laplacian *= rescale
    np.fill_diagonal(laplacian, 1.0)

    return rescale


def _inverse(matrix: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return the inverse of a matrix with a diagonal of about one, or raise an error if it is not accurate."""
    try:
        inverse = np.linalg.inv(matrix).astype(np.float64, copy=False)
    except np.linalg.LinAlgError:
        raise ScoreRangeError(SCORES_OUT_OF_RANGE) from None

    if not np.max(np.abs(inverse)) < LARGEST_INVERSE:
        raise ScoreRangeError(SCORES_OUT_OF_RANGE)

    return inverse


def _chain_inverse(matrix: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return the inverse of the matrix of a Markov chain, or raise an error if its scores are not unique."""
    try:
        return _inverse(matrix)
    except ScoreRangeError:
        raise ValueError(SCORES_NOT_UNIQUE) from None


def effective_clusters(effects: npt.NDArray[np.float64], group: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
    """
    Return the effective number of clusters of every difference of two scores, but at least 2.

    On the diagonal, it is the number of a score. The effects of every comparison (row) on the scores (columns)
    come from the clusters coded in `group`.
    """
    n = effects.shape[1]
    n_clusters = int(np.max(group, initial=0)) + 1
    effects = effects / (np.max(np.abs(effects), initial=0.0) or 1.0)
    sums = np.zeros((6, n, n))

    for i in range(n):
        differences = effects - effects[:, [i]]
        differences[:, i] = effects[:, i]
        apart, together, observed = np.zeros((3, n_clusters, n))
        np.add.at(apart, group, differences**2)
        np.add.at(together, group, np.abs(differences))
        np.add.at(observed, group, differences)
        parts = apart, together**2, observed**2, apart**2, apart * together**2, together**4
        sums[:, i] = [part.sum(axis=0) for part in parts]

    own = np.diag(sums[0])
    # What rounding leaves of two equal effects is not an effect.
    sums[:, sums[0] <= ROUNDING**2 * np.add.outer(own, own)] = 0.0

    return effective_number(*sums)


def sandwich(
    xs: npt.NDArray[np.int64],
    ys: npt.NDArray[np.int64],
    wins: npt.NDArray[np.float64],
    losses: npt.NDArray[np.float64],
    ties: npt.NDArray[np.float64],
    groups: npt.NDArray[np.int64],
    scores: npt.NDArray[np.float64],
    v: float,
    smoothing: float,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    """
    Return the clustered sandwich covariance of the log-scores of the Bradley-Terry and Newman methods.

    The second value is what `effective_clusters` returns. The tie parameter `v` is 0 without ties.
    """
    n = len(scores)
    codes, group = np.unique(groups, return_inverse=True)
    n_clusters = len(codes)

    if not n:
        return np.zeros((0, 0)), np.zeros((0, 0), dtype=np.int64)

    if n_clusters < 2:  # noqa: PLR2004
        msg = "the comparisons must come from at least two clusters"
        raise InsufficientDataError(msg)

    scale = float(np.max(wins + losses + ties, initial=0.0)) or 1.0
    wins, losses, ties = wins / scale, losses / scale, ties / scale
    total = wins + losses + ties

    # Davidson (1970): a tie has the odds 2v against the geometric mean of the scores; without ties,
    # this is the model of Bradley and Terry (1952).
    difference = np.log(scores[xs]) - np.log(scores[ys])
    x_share, y_share = expit(difference), expit(-difference)
    tie_odds = np.log(2 * v) - np.logaddexp(difference / 2, -difference / 2) if v > 0 else np.full_like(total, -np.inf)
    tied, decided = expit(tie_odds), expit(-tie_odds)
    lead = (x_share - y_share) / 2
    tie_curvature = total * tied * decided

    residual = wins * (decided * y_share + tied / 2) - losses * (decided * x_share + tied / 2) - ties * decided * lead
    curvature = total * decided * x_share * y_share + tie_curvature * lead**2

    information = np.zeros((n, n))
    np.add.at(information, (xs, ys), -curvature)
    np.add.at(information, (ys, xs), -curvature)

    if smoothing > 0:
        # The smoothing adds a diagonal; Boyd and Vandenberghe (2004), Appendix A.5.5: the Schur complement
        # eliminates the common scale of the scores.
        anchors = smoothing / scale * scores / scores.mean()
        information -= np.outer(anchors, anchors / anchors.sum())
        np.fill_diagonal(information, 0.0)

    rescale = _rescaled(information)

    comparison = np.arange(len(xs))
    contributions = np.zeros((len(xs), n))
    np.add.at(contributions, (comparison, xs), residual)
    np.add.at(contributions, (comparison, ys), -residual)
    contributions *= rescale

    tie_information = tie_curvature.sum()

    if tie_information > 0:
        # Boyd and Vandenberghe (2004), Appendix A.5.5: the Schur complement eliminates log v.
        cross = np.zeros(n)
        np.add.at(cross, xs, -tie_curvature * lead)
        np.add.at(cross, ys, tie_curvature * lead)
        cross *= rescale
        slope = cross / tie_information
        tie_residual = ties * decided - (wins + losses) * tied

        information -= np.outer(cross, slope)
        contributions -= np.outer(tie_residual, slope)

    bread = _inverse(information)
    clustered = np.zeros((n_clusters, n))
    np.add.at(clustered, group, contributions)
    meat = n_clusters / (n_clusters - 1) * clustered.T @ clustered
    bread *= rescale[:, np.newaxis]
    bread -= bread.mean(axis=0)
    cov: npt.NDArray[np.float64] = bread @ meat @ bread.T

    return (cov + cov.T) / 2, effective_clusters(contributions @ bread.T, group)


def _win_rate_effects(
    winners: npt.NDArray[np.int64],
    losers: npt.NDArray[np.int64],
    points: npt.NDArray[np.float64],
    comparison: npt.NDArray[np.int64],
    groups: npt.NDArray[np.int64],
    matrix: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    Return the effects of the comparisons on the average win rates, and the covariance of the added comparisons.

    The variance of a win rate p after n independent comparisons is p(1 - p) / n. It vanishes when p is 0 or 1,
    which is common after few comparisons, so this p counts two more wins and two more losses.
    """
    n = len(matrix)
    rates = win_rates(matrix)
    met = rates + rates.T > 0
    opponents = met.sum(axis=1)
    shares = points / matrix[winners, losers] * rates[winners, losers]

    # Cameron and Miller (2015), Section II, doi:10.3368/jhr.50.2.317: the variance of a mean of clusters that are
    # perfectly correlated inside is that of one comparison times the sum of the squared shares of the clusters.
    pairs = np.minimum(winners, losers) * n + np.maximum(winners, losers)
    cells = pairs * (int(np.max(groups)) + 1) + groups[comparison]
    _, first, cell = np.unique(cells, return_index=True, return_inverse=True)
    concentration = np.zeros((n, n))
    np.add.at(concentration, (winners[first], losers[first]), np.bincount(cell, shares) ** 2)
    concentration += concentration.T

    # Agresti and Coull (1998), doi:10.1080/00031305.1998.10480550: add two successes and two failures.
    more = 1 + 4 * concentration
    adjusted = np.where(met, (rates + 2 * concentration) / more, 0.0)
    effect = shares * adjusted[losers, winners] / np.sqrt(more[winners, losers])

    effects = np.zeros((len(groups), n))
    np.add.at(effects, (comparison, winners), effect / opponents[winners])
    np.add.at(effects, (comparison, losers), -effect / opponents[losers])

    variances = 2 * concentration**2 * (adjusted**2 + adjusted.T**2) / more
    added: npt.NDArray[np.float64] = -variances / np.outer(opponents, opponents)
    np.fill_diagonal(added, variances.sum(axis=1) / opponents**2)

    return effects, added


def linearized(
    method: str,
    xs: npt.NDArray[np.int64],
    ys: npt.NDArray[np.int64],
    wins: npt.NDArray[np.float64],
    losses: npt.NDArray[np.float64],
    groups: npt.NDArray[np.int64],
    scores: npt.NDArray[np.float64],
    damping: float,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    """
    Return the clustered covariance of the scores of the counting, average win rate, eigenvector, and PageRank methods.

    The second value is what `effective_clusters` returns. The effect of a comparison is its weight times
    the derivative of the scores with respect to this weight.
    A tie is a win for each side.
    """
    n = len(scores)
    codes, group = np.unique(groups, return_inverse=True)
    n_clusters = len(codes)

    if not n:
        return np.zeros((0, 0)), np.zeros((0, 0), dtype=np.int64)

    if n_clusters < 2:  # noqa: PLR2004
        msg = "the comparisons must come from at least two clusters"
        raise InsufficientDataError(msg)

    points = np.concatenate((wins, losses))
    won = points > 0
    points = points[won]
    winners, losers = np.concatenate((xs, ys))[won], np.concatenate((ys, xs))[won]
    comparison = np.tile(np.arange(len(xs)), 2)[won]

    if method == "counting":
        _check_squares(points)

    matrix = np.zeros((n, n))
    np.add.at(matrix, (winners, losers), points)

    effects: npt.NDArray[np.float64] = np.zeros((len(xs), n))
    added: npt.NDArray[np.float64] = np.zeros((n, n))

    if method == "counting":
        np.add.at(effects, (comparison, winners), points)

    elif method == "average_win_rate":
        effects, added = _win_rate_effects(winners, losers, points, comparison, group, matrix)

    elif method == "pagerank":
        # Langville and Meyer (2004), Eq. (5.2), doi:10.1080/15427951.2004.10129091:
        # the scores solve (I - damping * P) scores = (1 - damping) / n, so their derivative
        # is damping * (I - damping * P)⁻¹ dP scores. The columns of dP sum to zero, so adding 1/n to every entry
        # does not change the solution, and it exists with damping = 1, too, as in Golub and Meyer (1986),
        # doi:10.1137/0607031, for an irreducible chain; one that splits has no unique scores.
        totals = matrix.sum(axis=0)
        shares = np.divide(matrix, totals, out=np.full((n, n), 1 / n), where=totals > 0)
        effect = points / totals[losers] * scores[losers]
        lost = np.zeros((len(xs), n))
        np.add.at(effects, (comparison, winners), effect)
        np.add.at(lost, (comparison, losers), effect)
        effects = damping * (effects - lost @ shares.T) @ _chain_inverse(np.eye(n) - damping * shares + 1 / n).T

    else:
        # Fercoq (2014), Proposition 6, doi:10.1016/j.apnum.2012.12.006, after Nelson (1976):
        # the bordered matrix is invertible because the leading eigenvalue is simple,
        # and the scores keep the norm of 1.
        scale = float(np.max(matrix))
        matrix /= scale
        eigenvalue = scores @ matrix @ scores
        bordered = np.block([[eigenvalue * np.eye(n) - matrix, scores[:, np.newaxis]], [scores, np.zeros(1)]])
        np.add.at(effects, (comparison, winners), points / scale * scores[losers])
        effects = effects @ np.linalg.inv(bordered)[:n, :n].T

    clustered = np.zeros((n_clusters, n))
    np.add.at(clustered, group, effects)

    if method == "counting":
        # The effects of the clusters on a sum add up to the sum itself, not to zero.
        clustered -= clustered.mean(axis=0)

    # Efron (1981), doi:10.1093/biomet/68.3.589: the infinitesimal jackknife, which is the delta method;
    # clusters as in `svyrecvar` of the R package survey, after Binder (1983), doi:10.2307/1402588.
    cov: npt.NDArray[np.float64] = n_clusters / (n_clusters - 1) * (clustered.T @ clustered + added)
    constant = np.sqrt(np.diag(cov)) <= ROUNDING * np.abs(scores)
    cov[constant, :] = cov[:, constant] = 0.0

    return (cov + cov.T) / 2, effective_clusters(effects, group)


def _check_squares(points: npt.NDArray[np.float64]) -> None:
    """Raise an error if the variance of a sum of the points does not fit in floating-point numbers."""
    with np.errstate(over="ignore", under="ignore"):
        # The variance of a difference of two sums is at most 8 times the square of the total.
        largest = 8 * points.sum() ** 2
        fits = np.isfinite(largest) and np.max(points, initial=0.0) ** 2 >= np.finfo(np.float64).tiny

    if not fits:
        msg = "the covariance of counting overflows or vanishes with these weights; rescale them"
        raise WeightError(msg)
