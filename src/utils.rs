use std::collections::HashMap;
use std::hash::Hash;
use std::ops::AddAssign;

use ndarray::{Array2, ArrayView1, ArrayView2, Axis, ErrorKind, ShapeError, Zip};
use num_traits::{Float, Num};

use crate::Winner;
use crate::error::Error;

/// Checks if all the given arrays have the same length.
#[macro_export]
macro_rules! check_lengths {
    ($first:expr, $($rest:expr),+) => {
        $(
            if $first != $rest {
                return Err(ShapeError::from_kind(ErrorKind::IncompatibleShape).into());
            }
        )*
    };
}

/// Checks if the total number of items is consistent with the maximum value in the given arrays.
#[macro_export]
macro_rules! check_total {
    ($total:expr, $($xs:expr),+ $(,)?) => {{
        let max_value = std::iter::empty()
            $(
                .chain($xs.iter())
            )+
            .max()
            .map(|&x| x)
            .unwrap_or(0);

        if max_value >= $total {
            return Err(ShapeError::from_kind(ErrorKind::OutOfBounds).into());
        }
    }};
}

/// Creates a mapping from unique items to integer indices.
///
/// # Arguments
///
/// * `xs` - A 1D array of the first items in each comparison.
/// * `ys` - A 1D array of the second items in each comparison.
///
/// # Returns
///
/// A `HashMap` where keys are the unique items and values are their assigned indices.
#[allow(dead_code)]
#[must_use]
pub fn index<I: Eq + Hash + Clone>(xs: &ArrayView1<I>, ys: &ArrayView1<I>) -> HashMap<I, usize> {
    let mut index: HashMap<I, usize> = HashMap::new();

    for x in xs.iter().chain(ys.iter()) {
        let len = index.len();
        index.entry(x.clone()).or_insert(len);
    }

    index
}

/// Creates the win and tie matrices from the pairwise comparison data.
///
/// # Arguments
///
/// * `xs` - A 1D array of the first items in each comparison.
/// * `ys` - A 1D array of the second items in each comparison.
/// * `winners` - A 1D array of the winners of each comparison.
/// * `weights` - A 1D array of weights for each comparison.
/// * `total` - The total number of items.
///
/// # Returns
///
/// A tuple containing:
/// * The win matrix.
/// * The tie matrix.
///
/// # Errors
///
/// Returns an error if the input arrays have different lengths or indices exceed `total`.
pub fn matrices<A>(
    xs: &ArrayView1<usize>,
    ys: &ArrayView1<usize>,
    winners: &ArrayView1<Winner>,
    weights: &ArrayView1<A>,
    total: usize,
) -> Result<(Array2<A>, Array2<A>), ShapeError>
where
    A: Num + Copy + AddAssign,
{
    check_lengths!(xs.len(), ys.len(), winners.len(), weights.len());

    if xs.is_empty() {
        return Ok((Array2::zeros((total, total)), Array2::zeros((total, total))));
    }

    check_total!(total, xs, ys);

    let mut wins = Array2::zeros((total, total));
    let mut ties = Array2::zeros((total, total));

    Zip::from(xs).and(ys).and(winners).and(weights).for_each(
        |&x, &y, &winner, &weight| match winner {
            Winner::X => {
                wins[[x, y]] += weight;
            }
            Winner::Y => {
                wins[[y, x]] += weight;
            }
            Winner::Draw => {
                ties[[x, y]] += weight;
                ties[[y, x]] += weight;
            }
        },
    );

    Ok((wins, ties))
}

/// Combines the win and tie matrices with the given weights.
///
/// # Arguments
///
/// * `win_matrix` - The matrix of wins.
/// * `tie_matrix` - The matrix of ties.
/// * `win_weight` - The weight to apply to wins.
/// * `tie_weight` - The weight to apply to ties.
///
/// # Returns
///
/// A combined win+tie matrix.
pub fn weighted_matrix<A: Float>(
    win_matrix: &ArrayView2<A>,
    tie_matrix: &ArrayView2<A>,
    win_weight: A,
    tie_weight: A,
) -> Array2<A> {
    Zip::from(win_matrix)
        .and(tie_matrix)
        .map_collect(|&w, &t| w * win_weight + t * tie_weight)
}

/// Calculates the pairwise scores from a 1D array of scores.
///
/// The pairwise score between item `i` and item `j` is the probability that item `i` wins against item `j`.
///
/// # Arguments
///
/// * `scores` - A 1D array of scores for each item.
///
/// # Returns
///
/// A 2D array of pairwise scores; two zero scores give 0.5.
///
/// # Errors
///
/// Returns an error if a score is not finite or negative.
pub fn pairwise_scores<A: Float>(scores: &ArrayView1<A>) -> Result<Array2<A>, Error> {
    if scores.iter().any(|&s| !(s.is_finite() && s > A::zero())) {
        return Err(Error::Value(
            "scores must be finite and positive".to_owned(),
        ));
    }

    let n = scores.len();
    let mut pairwise = Array2::zeros((n, n));

    Zip::from(&mut pairwise)
        .and_broadcast(scores.view().insert_axis(Axis(1)))
        .and_broadcast(scores)
        .for_each(|p, &x, &y| {
            let m = x.max(y);
            *p = (x / m) / ((x / m) + (y / m));
        });

    Ok(pairwise)
}

#[cfg(test)]
pub mod fixtures {
    use crate::Winner;

    pub(crate) static XS: [usize; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 3, 3, 3, 3, 3, 4, 4];
    pub(crate) static YS: [usize; 16] = [1, 2, 2, 4, 0, 2, 2, 3, 4, 0, 1, 2, 4, 4, 0, 3];
    pub(crate) static WINNERS: [Winner; 16] = [
        Winner::Draw,
        Winner::Y,
        Winner::Draw,
        Winner::Draw,
        Winner::X,
        Winner::Draw,
        Winner::Draw,
        Winner::Draw,
        Winner::Draw,
        Winner::X,
        Winner::X,
        Winner::X,
        Winner::Draw,
        Winner::Draw,
        Winner::X,
        Winner::X,
    ];
    pub(crate) static WEIGHTS: [f64; 16] = [
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    ];
    pub(crate) static TOTAL: usize = 5;
}

#[cfg(test)]
mod tests {
    use super::{Array2, Winner, index, matrices, pairwise_scores};
    use ndarray::{Array1, array};

    #[test]
    fn test_index() {
        let xs = array![0, 1, 2, 3];
        let ys = array![1, 2, 3, 4];

        let expected = [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4)]
            .iter()
            .copied()
            .collect();

        let actual = index(&xs.view(), &ys.view());

        assert_eq!(actual, expected);
    }

    #[test]
    fn test_matrices() {
        let xs = array![0, 1, 2];
        let ys = array![1, 2, 3];
        let winners = array![Winner::X, Winner::Y, Winner::Draw];
        let weights = array![1, 1, 1];

        let expected_wins = array![
            [0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ];

        let expected_ties = array![
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0],
        ];

        let (wins, ties) =
            matrices(&xs.view(), &ys.view(), &winners.view(), &weights.view(), 5).unwrap();

        assert_eq!(wins, expected_wins);
        assert_eq!(ties, expected_ties);
    }

    #[test]
    fn test_matrices_empty() {
        let empty = Array1::<usize>::zeros(0);
        let winners = Array1::<Winner>::from(vec![]);
        let weights = Array1::<f64>::zeros(0);

        let (wins, ties) = matrices(
            &empty.view(),
            &empty.view(),
            &winners.view(),
            &weights.view(),
            3,
        )
        .unwrap();

        assert_eq!(wins, Array2::<f64>::zeros((3, 3)));
        assert_eq!(ties, Array2::<f64>::zeros((3, 3)));
    }

    #[test]
    fn test_pairwise_scores() {
        let scores = array![1.0, 1.0, 3.0];

        let expected = array![[0.50, 0.50, 0.25], [0.50, 0.50, 0.25], [0.75, 0.75, 0.50]];

        let actual = pairwise_scores(&scores.view()).unwrap();

        assert_eq!(actual, expected);
        assert!(pairwise_scores(&array![f64::NAN].view()).is_err());
        assert!(pairwise_scores(&array![-1.0].view()).is_err());
        assert!(pairwise_scores(&array![0.0].view()).is_err());
    }
}
