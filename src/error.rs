use std::borrow::Cow;
use std::fmt;

use ndarray::ShapeError;

/// Every error of Evalica. Each variant has the same exception name in every binding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// The inputs have mismatching lengths or shapes.
    LengthMismatch,
    /// An index is out of range.
    IndexOutOfRange,
    /// A winner code is not a known winner.
    UnknownWinner(String),
    /// The distance is not a known distance.
    UnknownDistance(String),
    /// There are too few units, comparisons, clusters of them, or resamples to compute anything.
    InsufficientData(Cow<'static, str>),
    /// No unit has at least two ratings.
    InsufficientRatings,
    /// The ratings do not vary, so alpha is undefined.
    NoVariation,
    /// A weight is negative or not finite.
    InvalidWeight,
    /// The weights overflow when summed.
    WeightOverflow,
    /// The square of the sum of the weights overflows, or that of the largest weight vanishes.
    WeightRange,
    /// The elements split into groups that never lose to the later groups, so the scores do not exist.
    Separated {
        /// The groups, each never losing to the groups after it.
        groups: Vec<Vec<usize>>,
        /// The suggested remedy.
        hint: &'static str,
    },
    /// Groups of elements were hardly compared with each other, so the scores cannot be found.
    WeaklyLinked {
        /// The groups.
        groups: Vec<Vec<usize>>,
    },
    /// The scores do not fit in floating-point numbers.
    ScoreRange,
    /// The tie parameter of Newman's method does not exist because no cycle of results has more wins than ties.
    UndefinedTieParameter,
    /// An argument is invalid.
    Value(String),
}

impl Error {
    /// The name of the exception in every binding.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::LengthMismatch => "LengthMismatchError",
            Self::IndexOutOfRange => "IndexError",
            Self::UnknownWinner(_) => "UnknownWinnerError",
            Self::UnknownDistance(_) => "UnknownDistanceError",
            Self::InsufficientData(_) => "InsufficientDataError",
            Self::InsufficientRatings => "InsufficientRatingsError",
            Self::NoVariation => "NoVariationError",
            Self::InvalidWeight | Self::WeightOverflow | Self::WeightRange => "WeightError",
            Self::Separated { .. } => "SeparationError",
            Self::ScoreRange => "ScoreRangeError",
            Self::WeaklyLinked { .. } | Self::UndefinedTieParameter => "ScoresUndefinedError",
            Self::Value(_) => "ValueError",
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch => f.write_str("mismatching input shapes"),
            Self::IndexOutOfRange => f.write_str("index out of range"),
            Self::UnknownWinner(code) => write!(
                f,
                "invalid winner value {code}; use 1 when X won, 2 when Y won, or 0 for a draw"
            ),
            Self::UnknownDistance(distance) => write!(
                f,
                "unknown distance '{distance}'; use nominal, ordinal, interval or ratio"
            ),
            Self::InsufficientData(message) => f.write_str(message),
            Self::InsufficientRatings => f.write_str("no unit has two or more ratings"),
            Self::NoVariation => f.write_str(
                "alpha is undefined because the expected disagreement is zero: the ratings do not vary",
            ),
            Self::InvalidWeight => f.write_str("weights must be finite and non-negative"),
            Self::WeightOverflow => f.write_str("weights overflow when summed"),
            Self::WeightRange => f.write_str(
                "the covariance of counting overflows or vanishes with these weights; rescale them",
            ),
            Self::Separated { groups, hint } => {
                let listing: Vec<String> = groups.iter().map(|group| format!("{group:?}")).collect();
                write!(
                    f,
                    "the scores do not exist because each group never lost to a later one: {}; {hint}",
                    listing.join(" > ")
                )
            }
            Self::WeaklyLinked { groups } => {
                let listing: Vec<String> = groups.iter().map(|group| format!("{group:?}")).collect();
                write!(
                    f,
                    "the scores cannot be found because these groups were hardly compared with each other: {}; \
                     add comparisons between them or rank each group alone",
                    listing.join(", ")
                )
            }
            Self::UndefinedTieParameter => f.write_str(
                "the tie parameter does not exist because no cycle of results has more wins than ties; use bradley_terry",
            ),
            Self::ScoreRange => f.write_str(
                "the scores do not fit in floating-point numbers; use bradley_terry with smoothing > 0",
            ),
            Self::Value(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for Error {}

impl From<ShapeError> for Error {
    fn from(_: ShapeError) -> Self {
        Self::LengthMismatch
    }
}
