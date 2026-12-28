"""Evalica, your favourite evaluation toolkit."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

from . import lint
from ._agreement import (
    AlphaBootstrapResult,
    AlphaConfidenceIntervalResult,
    AlphaResult,
    DistanceFunc,
    DistanceName,
    alpha,
    alpha_bootstrap,
    alpha_confidence_interval,
)
from ._errors import (
    AssumptionWarning,
    ConvergenceWarning,
    EvalicaWarning,
    FewDisagreementsWarning,
    FewDrawsWarning,
    InsufficientDataError,
    InsufficientRatingsError,
    LengthMismatchError,
    NonNumericRatingsError,
    NoVariationError,
    OneSidedPairsWarning,
    RustExtensionWarning,
    ScoreDimensionError,
    ScoreRangeError,
    ScoresUndefinedError,
    SelfComparisonWarning,
    SeparationError,
    SkewedDrawsWarning,
    SmallSampleWarning,
    UndefinedResamplesWarning,
    UnevenComparisonsWarning,
    UnknownDistanceError,
    UnknownWinnerError,
    WeightError,
    ZeroWidthWarning,
)
from ._inputs import WINNERS, Winner, indexing
from ._judge import JudgeCheck, judge_check
from ._leaderboard import Leaderboard, leaderboard, rank_intervals
from ._rankings import (
    AverageWinRateResult,
    BradleyTerryResult,
    CountingResult,
    EigenResult,
    EloResult,
    MatricesResult,
    NewmanResult,
    PageRankResult,
    RankingMethod,
    Result,
    average_win_rate,
    bradley_terry,
    counting,
    eigen,
    elo,
    matrices,
    newman,
    pagerank,
    pairwise_frame,
    pairwise_scores,
)
from ._solver import PYO3_AVAILABLE, SOLVER, SolverError, SolverName
from ._tables import TablePairs, table_pairs
from ._uncertainty import BootstrapResult, CovarianceResult, bootstrap, covariance

__version__ = "0.7.0rc2"
"""The version of Evalica."""

_HAS_BLAS: bool = False


if TYPE_CHECKING:
    HAS_BLAS: bool
    """Deprecated: always False."""
else:

    def __getattr__(name: str) -> bool:
        if name == "HAS_BLAS":
            warnings.warn(
                "evalica.HAS_BLAS is deprecated and always False: the Rust extension no longer uses BLAS; "
                "it will be removed in a future release",
                DeprecationWarning,
                stacklevel=2,
            )
            return _HAS_BLAS

        msg = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(msg)


__all__ = [
    "PYO3_AVAILABLE",
    "SOLVER",
    "WINNERS",
    "AlphaBootstrapResult",
    "AlphaConfidenceIntervalResult",
    "AlphaResult",
    "AssumptionWarning",
    "AverageWinRateResult",
    "BootstrapResult",
    "BradleyTerryResult",
    "ConvergenceWarning",
    "CountingResult",
    "CovarianceResult",
    "DistanceFunc",
    "DistanceName",
    "EigenResult",
    "EloResult",
    "EvalicaWarning",
    "FewDisagreementsWarning",
    "FewDrawsWarning",
    "InsufficientDataError",
    "InsufficientRatingsError",
    "JudgeCheck",
    "Leaderboard",
    "LengthMismatchError",
    "MatricesResult",
    "NewmanResult",
    "NoVariationError",
    "NonNumericRatingsError",
    "OneSidedPairsWarning",
    "PageRankResult",
    "RankingMethod",
    "Result",
    "RustExtensionWarning",
    "ScoreDimensionError",
    "ScoreRangeError",
    "ScoresUndefinedError",
    "SelfComparisonWarning",
    "SeparationError",
    "SkewedDrawsWarning",
    "SmallSampleWarning",
    "SolverError",
    "SolverName",
    "TablePairs",
    "UndefinedResamplesWarning",
    "UnevenComparisonsWarning",
    "UnknownDistanceError",
    "UnknownWinnerError",
    "WeightError",
    "Winner",
    "ZeroWidthWarning",
    "__version__",
    "alpha",
    "alpha_bootstrap",
    "alpha_confidence_interval",
    "average_win_rate",
    "bootstrap",
    "bradley_terry",
    "counting",
    "covariance",
    "eigen",
    "elo",
    "indexing",
    "judge_check",
    "leaderboard",
    "lint",
    "matrices",
    "newman",
    "pagerank",
    "pairwise_frame",
    "pairwise_scores",
    "rank_intervals",
    "table_pairs",
]
