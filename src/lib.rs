//! Evalica ranks elements from pairwise comparisons and measures the agreement of annotators.
//!
//! Elements are indices from `0` to `total - 1`. Three experts compared pizza, burger and sushi:
//!
//! ```
//! use evalica::{Winner, elo::elo};
//! use ndarray::array;
//!
//! // pizza = 0, burger = 1, sushi = 2
//! let xs = array![0, 1, 0];
//! let ys = array![1, 2, 2];
//! let winners = array![Winner::X, Winner::Y, Winner::Draw];
//! let weights = array![1.0, 1.0, 1.0];
//!
//! // initial, base, scale, k, win_weight, tie_weight
//! let scores = elo(&xs.view(), &ys.view(), &winners.view(), &weights.view(), 3, 1000.0, 10.0, 400.0, 4.0, 1.0, 0.5)?;
//!
//! assert_eq!(format!("{scores:.6}"), "[1001.999934, 996.011513, 1001.988553]");
//! # Ok::<(), evalica::error::Error>(())
//! ```
//!
//! The other methods take a matrix of wins, where `wins[[i, j]]` is how often element `i` beat element `j`.
//! [`utils::matrices`] builds it from the comparisons.
//!
//! ```
//! use evalica::{Winner, bradley_terry::bradley_terry, utils::{matrices, weighted_matrix}};
//! use ndarray::array;
//!
//! let xs = array![0, 1, 0, 1];
//! let ys = array![1, 2, 2, 0];
//! let winners = array![Winner::X, Winner::Y, Winner::Draw, Winner::X];
//! let weights = array![1.0, 1.0, 1.0, 1.0];
//!
//! let (wins, ties) = matrices(&xs.view(), &ys.view(), &winners.view(), &weights.view(), 3)?;
//! let matrix = weighted_matrix(&wins.view(), &ties.view(), 1.0, 0.5);
//! let (scores, convergence) = bradley_terry(&matrix.view(), 0.0, 1e-6, 100)?;
//!
//! assert!(convergence.converged);
//! assert!(scores[2] > scores[1]);
//! # Ok::<(), evalica::error::Error>(())
//! ```
//!
//! [`alpha`] measures the agreement of annotators beyond chance, with a closed-form confidence interval:
//!
//! ```
//! use evalica::alpha::{Distance, alpha_confidence_interval_from_factorized};
//! use ndarray::array;
//!
//! // one row per unit, one column per rater: the index of the rating in `values`, or -1 if missing
//! let codes = array![
//!     [0, 0, -1, 0],
//!     [1, 1, 2, 1],
//!     [2, 2, 2, 2],
//!     [2, 2, 2, 2],
//!     [1, 1, 1, 1],
//!     [0, 1, 2, 3],
//!     [3, 3, 3, 3],
//!     [0, 0, 1, 0],
//!     [1, 1, 1, 1],
//!     [-1, 4, 4, 4],
//!     [-1, -1, 0, 0]
//! ];
//! let values = [1.0, 2.0, 3.0, 4.0, 5.0];
//! let clusters: Vec<usize> = (0..codes.nrows()).collect(); // every unit is its own cluster
//!
//! let result = alpha_confidence_interval_from_factorized(&codes.view(), &values, Distance::Nominal, &clusters, 0.95)?;
//!
//! assert_eq!(
//!     format!("{:.3} ± {:.3}, 95% CI [{:.3}, {:.3}]", result.alpha, result.stderr, result.low, result.high),
//!     "0.743 ± 0.142, 95% CI [0.246, 0.931]"
//! );
//! # Ok::<(), evalica::error::Error>(())
//! ```
//!
//! Every check runs before the computation and returns a named [`error::Error`].
//! The Python package, its documentation and the walkthroughs on public data are at <https://evalica.readthedocs.io/>.

use ndarray::ArrayView1;

/// Implements Krippendorff's alpha for inter-rater reliability.
pub mod alpha;
/// Implements the Bradley–Terry model and related methods.
pub mod bradley_terry;
/// Checks the options once for every binding.
pub mod checks;
/// Implements counting-based rating methods.
pub mod counting;
/// Estimates the covariance of the scores of Bradley–Terry and Newman.
pub mod covariance;
/// Implements the Elo rating system.
pub mod elo;
/// Defines the errors of every binding.
pub mod error;
/// Implements rank intervals.
pub mod leaderboard;
/// Implements linear algebra-based rating methods.
pub mod linalg;
/// Ranks comparisons with any method and bootstraps it.
pub mod method;
#[cfg(feature = "python")]
mod python;
/// Contains utility functions and macros.
pub mod utils;
#[cfg(feature = "wasm")]
pub mod wasm;

/// How an iterative solver stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Convergence {
    /// The number of iterations performed.
    pub iterations: usize,
    /// Whether the change in the last iteration was below the tolerance.
    pub converged: bool,
}

/// The outcome of the pairwise comparison.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Winner {
    /// There is a tie.
    Draw = 0,
    /// The first element won.
    X = 1,
    /// The second element won.
    Y = 2,
}

impl TryFrom<u8> for Winner {
    type Error = error::Error;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Draw),
            1 => Ok(Self::X),
            2 => Ok(Self::Y),
            _ => Err(error::Error::UnknownWinner),
        }
    }
}

impl Winner {
    /// Reinterprets the winner codes as winners without copying.
    ///
    /// # Errors
    ///
    /// Returns an error if any code is not a valid winner.
    pub fn view_from<'a>(codes: &ArrayView1<'a, u8>) -> Result<ArrayView1<'a, Self>, error::Error> {
        if codes.iter().any(|&code| Self::try_from(code).is_err()) {
            return Err(error::Error::UnknownWinner);
        }

        // SAFETY: Winner is repr(u8) and every code is a valid discriminant.
        Ok(unsafe { codes.raw_view().cast::<Self>().deref_into_view() })
    }
}

impl From<Winner> for u8 {
    fn from(val: Winner) -> Self {
        match val {
            Winner::Draw => 0,
            Winner::X => 1,
            Winner::Y => 2,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Winner;
    use ndarray::{array, s};

    #[test]
    fn test_view_from() {
        let codes = array![1u8, 0, 2, 7, 2];

        let winners = Winner::view_from(&codes.slice(s![..3])).unwrap();
        assert_eq!(winners, array![Winner::X, Winner::Draw, Winner::Y]);

        let strided = Winner::view_from(&codes.slice(s![..;2])).unwrap();
        assert_eq!(strided, array![Winner::X, Winner::Y, Winner::Y]);

        let invalid = Winner::view_from(&codes.slice(s![1..;2])).unwrap_err();
        assert_eq!(invalid, crate::error::Error::UnknownWinner);
    }
}
