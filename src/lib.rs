//! Evalica ranks elements from pairwise comparisons and measures the agreement of annotators.
//!
//! Elements are indices from `0` to `total - 1`; [`utils::indexing`] numbers names. Three experts compared pizza,
//! burger and sushi:
//!
//! ```
//! use evalica::{Comparisons, Elo, Method, Winner};
//!
//! // pizza = 0, burger = 1, sushi = 2
//! let winners = [Winner::X, Winner::Y, Winner::Draw];
//! let comparisons = Comparisons::new(&[0, 1, 0], &[1, 2, 2], &winners, 3);
//! let fit = Method::from(Elo::default()).fit(&comparisons)?;
//!
//! assert_eq!(format!("{:.6}", fit.scores), "[1001.999934, 996.011513, 1001.988553]");
//! # Ok::<(), evalica::Error>(())
//! ```
//!
//! The options of every [`Method`] have the defaults of Python; set the others by name. The weights of the
//! comparisons, wins and ties are fields of [`Comparisons`]:
//!
//! ```
//! use evalica::{BradleyTerry, Comparisons, Method, Winner};
//!
//! let winners = [Winner::X, Winner::Y, Winner::Draw, Winner::X];
//! let comparisons = Comparisons {
//!     weights: Some((&[1.0, 1.0, 2.0, 1.0]).into()),
//!     ..Comparisons::new(&[0, 1, 0, 1], &[1, 2, 2, 0], &winners, 3)
//! };
//! let method = Method::from(BradleyTerry { smoothing: 1.0, ..Default::default() });
//! let fit = method.fit(&comparisons)?;
//!
//! assert_eq!(format!("{:.3}", fit.scores), "[1.009, 0.773, 1.283]");
//! # Ok::<(), evalica::Error>(())
//! ```
//!
//! The [`covariance`](covariance::covariance) of the scores tells which ranks are settled:
//!
//! ```
//! use evalica::{BradleyTerry, Comparisons, Method, Winner, covariance::covariance, leaderboard::rank_covariance};
//!
//! let xs = [0, 0, 1, 1, 2, 0, 2, 1].repeat(30);
//! let ys = [1, 2, 2, 0, 0, 1, 1, 2].repeat(30);
//! let (x, y, draw) = (Winner::X, Winner::Y, Winner::Draw);
//! let winners = [x, y, x, y, y, x, draw, x].repeat(30);
//!
//! let comparisons = Comparisons::new(&xs, &ys, &winners, 3);
//! let clusters: Vec<usize> = (0..xs.len()).collect(); // every comparison is its own cluster
//! let result = covariance(&Method::from(BradleyTerry::default()), &comparisons, &clusters)?;
//!
//! // n_clusters, confidence_level, simultaneous
//! let ranks = rank_covariance(&result.scores.view(), &result.cov.view(), Some(&result.n_clusters), 0.95, true)?.ranks;
//!
//! assert_eq!(ranks.n_better.to_vec(), [0, 1, 2]); // every rank is settled
//! # Ok::<(), evalica::Error>(())
//! ```
//!
//! [`method::bootstrap`] refits any method on resampled comparisons. The modules of the methods, such as [`elo`]
//! and [`bradley_terry`], have the functions underneath, which work on matrices of wins from [`utils::matrices`].
//!
//! [`scores::leaderboard`] ranks models by their scores on the items of a benchmark:
//!
//! ```
//! use evalica::{ItemScores, ndarray::array, scores::leaderboard};
//!
//! // one row per model, one column per question: 1 for a correct answer, 0 for a wrong one, NaN if missing
//! let answers = array![
//!     [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0],
//!     [1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0],
//!     [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
//! ];
//!
//! // confidence_level, simultaneous
//! let board = leaderboard(&ItemScores::new(&answers), 0.95, true)?;
//!
//! assert_eq!(format!("{:.2}", board.scores), "[0.92, 0.75, 0.17]");
//! assert_eq!(board.ranks.n_better.to_vec(), [0, 0, 2]); // two models are clearly better than the last one
//! # Ok::<(), evalica::Error>(())
//! ```
//!
//! [`alpha`] measures the agreement of annotators beyond chance, with a closed-form confidence interval:
//!
//! ```
//! use evalica::{alpha::{Distance, alpha_confidence_interval_from_factorized}, ndarray::array};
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
//!     "0.743 ± 0.142, 95% CI [0.297, 0.934]"
//! );
//! # Ok::<(), evalica::Error>(())
//! ```
//!
//! [`judge::judge_check`] tests whether an LLM judge can replace the human annotators:
//!
//! ```
//! use evalica::{JudgeOptions, judge::judge_check, ndarray::{Array1, Array2}};
//!
//! // one row per annotator, one column per answer: 1 for right, 0 for wrong, NaN if missing
//! let humans = [
//!     [1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0].repeat(10),
//!     [1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0].repeat(10),
//!     [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0].repeat(10),
//! ];
//! let humans = Array2::from_shape_vec((3, 120), humans.concat())?;
//! let judge = Array1::from([1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0].repeat(10));
//!
//! let options = JudgeOptions { epsilon: 0.1, ..Default::default() };
//! let result = judge_check(&judge.view(), &humans.view(), &options)?;
//!
//! assert!(result.passed);
//! assert_eq!(format!("{:.3}", result.annotators[1].p_value), "0.004");
//! # Ok::<(), evalica::Error>(())
//! ```
//!
//! Invalid input is rejected before the computation with a named [`Error`]. Pizza has won every comparison here, and no
//! finite scores exist:
//!
//! ```
//! use evalica::{BradleyTerry, Comparisons, Error, Method, Winner};
//!
//! let winners = [Winner::X, Winner::Draw];
//! let comparisons = Comparisons::new(&[0, 1], &[1, 2], &winners, 3);
//! let result = Method::from(BradleyTerry::default()).fit(&comparisons);
//!
//! assert!(matches!(result, Err(Error::Separated { groups, .. }) if groups == [vec![0], vec![1, 2]]));
//! ```
//!
//! The Python package, its documentation and the walkthroughs on public data are at <https://evalica.readthedocs.io/>.

use ndarray::ArrayView1;

/// Implements Krippendorff's alpha for inter-rater reliability.
pub mod alpha;
/// Implements the Bradley–Terry model and related methods.
pub mod bradley_terry;
/// Checks the options once for every binding.
pub mod checks;
/// Counts the clusters that decide the uncertainty of a score.
mod clusters;
/// Implements counting-based rating methods.
pub mod counting;
/// Estimates the covariance of the scores of every method except the average win rate and Elo.
pub mod covariance;
/// Implements the Elo rating system.
pub mod elo;
/// Defines the errors of every binding.
pub mod error;
/// Tests whether a judge can replace the human annotators.
pub mod judge;
/// Implements rank intervals.
pub mod leaderboard;
/// Implements linear algebra-based rating methods.
pub mod linalg;
/// Finds the problems of the data before any method runs.
pub mod lint;
/// Ranks comparisons with any method and bootstraps it.
pub mod method;
#[cfg(feature = "python")]
mod python;
/// Ranks models by their scores on the items of a benchmark.
pub mod scores;
/// Contains utility functions and macros.
pub mod utils;
/// Defines the warnings of every binding.
pub mod warning;
/// Binds the core to JavaScript.
#[cfg(feature = "wasm")]
pub mod wasm;

pub use error::Error;
pub use judge::JudgeOptions;
pub use method::{BradleyTerry, Comparisons, Eigen, Elo, Fit, Method, Newman, PageRank};
/// The version of `ndarray` whose arrays the functions take.
pub use ndarray;
pub use scores::ItemScores;
pub use warning::Warning;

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
            _ => Err(error::Error::UnknownWinner(value.to_string())),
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
        for &code in codes {
            Self::try_from(code)?;
        }

        // SAFETY: Winner is repr(u8) and every code is a valid discriminant.
        Ok(unsafe { codes.raw_view().cast::<Self>().deref_into_view() })
    }
}

impl From<Winner> for u8 {
    fn from(val: Winner) -> Self {
        val as Self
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
        assert_eq!(invalid, crate::error::Error::UnknownWinner("7".to_owned()));
    }
}
