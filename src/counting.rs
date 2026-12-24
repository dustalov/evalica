use std::ops::AddAssign;

use ndarray::{Array1, ArrayView2, Axis, Zip};
use num_traits::Float;

use crate::error::Error;

/// Sums the weighted wins and ties of each item.
///
/// # Arguments
///
/// * `matrix` - A square matrix where `matrix[[i, j]]` is the weighted number of wins and ties of `i` over `j`.
///
/// # Returns
///
/// A 1D array of scores for each item.
///
/// # Errors
///
/// Returns an error if the matrix is not square.
pub fn counting<A: Float>(matrix: &ArrayView2<A>) -> Result<Array1<A>, Error> {
    if !matrix.is_square() {
        return Err(Error::LengthMismatch);
    }

    Ok(matrix.map_axis(Axis(1), |row| {
        row.iter().fold(A::zero(), |sum, &value| sum + value)
    }))
}

/// The share of wins among the wins and losses, whose sum can overflow, or nothing without any.
pub(crate) fn win_rate<A: Float>(wins: A, losses: A) -> Option<A> {
    let largest = wins.max(losses);

    (largest > A::zero()).then(|| (wins / largest) / (wins / largest + losses / largest))
}

/// Averages the win rates of each item against the items it was compared with.
///
/// # Arguments
///
/// * `matrix` - A square matrix where `matrix[[i, j]]` is the weighted number of wins and ties of `i` over `j`.
///
/// # Returns
///
/// A 1D array of scores for each item.
///
/// # Errors
///
/// Returns an error if the matrix is not square.
pub fn average_win_rate<A: Float + AddAssign>(matrix: &ArrayView2<A>) -> Result<Array1<A>, Error> {
    if !matrix.is_square() {
        return Err(Error::LengthMismatch);
    }

    let mut scores = Array1::zeros(matrix.nrows());

    // LMSYS Chatbot Arena notebook: the mean of the win fractions against every opponent met.
    Zip::from(&mut scores)
        .and(matrix.rows())
        .and(matrix.columns())
        .for_each(|score, row, column| {
            let mut sum = A::zero();
            let mut opponents = A::zero();

            Zip::from(&row).and(&column).for_each(|&wins, &losses| {
                if let Some(rate) = win_rate(wins, losses) {
                    sum += rate;
                    opponents += A::one();
                }
            });

            if opponents > A::zero() {
                *score = sum / opponents;
            }
        });

    Ok(scores)
}

/// Finds the pairs, winner first, where one item won every comparison, so that no resample changes their win rate.
///
/// `matrix[[i, j]]` is the weighted number of wins and ties of `i` over `j`.
#[must_use]
pub fn one_sided_pairs(matrix: &ArrayView2<f64>) -> Vec<(usize, usize)> {
    matrix
        .indexed_iter()
        .filter(|&((i, j), &wins)| win_rate(wins, matrix[[j, i]]).is_some_and(|rate| rate >= 1.0))
        .map(|(pair, _)| pair)
        .collect()
}

#[cfg(test)]
mod tests {
    use ndarray::{ArrayView1, array};

    use crate::utils;
    use crate::utils::{matrices, weighted_matrix};

    use super::{average_win_rate, counting, one_sided_pairs};

    fn fixture() -> ndarray::Array2<f64> {
        let xs = ArrayView1::from(&utils::fixtures::XS);
        let ys = ArrayView1::from(&utils::fixtures::YS);
        let winners = ArrayView1::from(&utils::fixtures::WINNERS);
        let weights = ArrayView1::from(&utils::fixtures::WEIGHTS);

        let (win_matrix, tie_matrix) =
            matrices(&xs, &ys, &winners, &weights, utils::fixtures::TOTAL).unwrap();

        weighted_matrix(&win_matrix.view(), &tie_matrix.view(), 1.0, 0.5)
    }

    #[test]
    fn test_counting() {
        let expected = array![1.5, 3.0, 3.0, 4.5, 4.0];

        assert_eq!(counting(&fixture().view()).unwrap(), expected);
    }

    #[test]
    fn test_average_win_rate() {
        let expected = array![0.1875, 0.5, 0.4375, 0.7708333333333334, 0.6388888888888888];

        assert_eq!(average_win_rate(&fixture().view()).unwrap(), expected);
    }

    #[test]
    fn test_one_sided_pairs() {
        // The last pair has lost its single loss to rounding, as its win rate has.
        let matrix = array![
            [0.0, 2.0, 1.0, 1e20],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ];

        assert_eq!(one_sided_pairs(&matrix.view()), [(0, 1), (0, 3)]);
    }

    #[test]
    fn test_empty() {
        let matrix = ndarray::Array2::<f64>::zeros((0, 0));

        assert_eq!(counting(&matrix.view()).unwrap().len(), 0);
        assert_eq!(average_win_rate(&matrix.view()).unwrap().len(), 0);
    }
}
