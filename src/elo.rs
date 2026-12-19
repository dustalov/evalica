use std::ops::AddAssign;

use ndarray::{Array1, ArrayView1, ErrorKind, ShapeError, Zip};
use num_traits::Float;

use crate::error::Error;
use crate::support::{check_non_negative, is_non_negative};
use crate::{Winner, check_lengths, check_total};

/// Implements the Elo rating system.
///
/// The Elo rating system is a method for calculating the relative skill levels of players in zero-sum games.
///
/// # Arguments
///
/// * `xs` - A 1D array of the first items in each comparison.
/// * `ys` - A 1D array of the second items in each comparison.
/// * `winners` - A 1D array of the winners of each comparison.
/// * `weights` - A 1D array of weights for each comparison.
/// * `total` - The total number of items.
/// * `initial` - The initial rating for each item.
/// * `base` - The base of the logarithm for the Elo formula.
/// * `scale` - The scale factor for the Elo formula.
/// * `k` - The K-factor for the Elo formula.
/// * `win_weight` - The weight of a win.
/// * `tie_weight` - The weight of a tie.
///
/// # Returns
///
/// A 1D array of scores for each item.
///
/// # Errors
///
/// Returns an error if input arrays have mismatched lengths or contain out-of-range indices,
/// if a parameter or weight is invalid, or if the weights are so large that the ratings could overflow.
pub fn elo<A>(
    xs: &ArrayView1<usize>,
    ys: &ArrayView1<usize>,
    winners: &ArrayView1<Winner>,
    weights: &ArrayView1<A>,
    total: usize,
    initial: A,
    base: A,
    scale: A,
    k: A,
    win_weight: A,
    tie_weight: A,
) -> Result<Array1<A>, Error>
where
    A: Float + AddAssign,
{
    check_lengths!(xs.len(), ys.len(), winners.len(), weights.len());

    for (name, value) in [("initial", initial), ("k", k)] {
        if !value.is_finite() {
            return Err(Error::Value(format!("{name} must be finite")));
        }
    }

    check_non_negative("win_weight", win_weight)?;
    check_non_negative("tie_weight", tie_weight)?;

    if !(base.is_finite() && base > A::zero()) {
        return Err(Error::Value("base must be finite and positive".to_owned()));
    }

    if !(scale.is_finite() && scale != A::zero()) {
        return Err(Error::Value("scale must be finite and non-zero".to_owned()));
    }

    if !weights.iter().all(|&weight| is_non_negative(weight)) {
        return Err(Error::InvalidWeight);
    }

    if xs.is_empty() {
        return Ok(Array1::from_elem(total, initial));
    }

    check_total!(total, xs, ys);

    let points = win_weight.abs().max(tie_weight.abs()) + A::one();
    let mut bound = A::zero();

    for &weight in weights {
        bound += weight * points;
    }

    if !(bound.is_finite() && (initial.abs() + k.abs() * bound).is_finite()) {
        return Err(Error::WeightOverflow);
    }

    let mut scores = Array1::from_elem(total, initial);
    Zip::from(xs)
        .and(ys)
        .and(winners)
        .and(weights)
        .for_each(|&x, &y, &winner, &weight| {
            if x == y {
                return;
            }

            // Elo (1978): logistic expected score; the rating moves by k times actual minus expected.
            let expected_x = A::one() / (A::one() + base.powf((scores[y] - scores[x]) / scale));
            let expected_y = A::one() / (A::one() + base.powf((scores[x] - scores[y]) / scale));

            let (scored_x, scored_y) = match winner {
                Winner::X => (weight * win_weight, A::zero()),
                Winner::Y => (A::zero(), weight * win_weight),
                Winner::Draw => (weight * tie_weight, weight * tie_weight),
            };

            scores[x] += k * (scored_x - weight * expected_x);
            scores[y] += k * (scored_y - weight * expected_y);
        });

    Ok(scores)
}

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq as assert_approx_eq;
    use ndarray::array;

    use super::*;

    #[test]
    fn test_elo() {
        let xs = array![3, 2, 1, 0];
        let ys = array![0, 1, 2, 3];
        let winners = array![Winner::X, Winner::Draw, Winner::Y, Winner::X];
        let weights = array![1.0, 1.0, 1.0, 1.0];
        let initial: f64 = 1500.0;
        let base: f64 = 10.0;
        let scale: f64 = 400.0;
        let k: f64 = 30.0;

        let expected = array![1501.0, 1485.0, 1515.0, 1498.0];

        let actual = elo(
            &xs.view(),
            &ys.view(),
            &winners.view(),
            &weights.view(),
            5,
            initial,
            base,
            scale,
            k,
            1.0,
            0.5,
        )
        .unwrap();

        for (a, b) in actual.iter().zip(expected.iter()) {
            assert_approx_eq!(*a, *b, epsilon = 1e-0);
        }
    }

    #[test]
    fn test_elo_empty() {
        let empty = Array1::<usize>::zeros(0);
        let winners = Array1::<Winner>::from(vec![]);
        let weights = Array1::<f64>::zeros(0);

        let actual = elo(
            &empty.view(),
            &empty.view(),
            &winners.view(),
            &weights.view(),
            3,
            1500.0,
            10.0,
            400.0,
            30.0,
            1.0,
            0.5,
        )
        .unwrap();

        assert_eq!(actual, Array1::from_elem(3, 1500.0));
    }

    #[test]
    fn test_elo_errors() {
        let xs = array![0, 1];
        let ys = array![1, 0];
        let winners = array![Winner::X, Winner::Y];
        let run = |weights: Array1<f64>, base: f64, scale: f64| {
            elo(
                &xs.view(),
                &ys.view(),
                &winners.view(),
                &weights.view(),
                2,
                1500.0,
                base,
                scale,
                30.0,
                1.0,
                0.5,
            )
        };

        assert_eq!(
            run(array![1.0, -1.0], 10.0, 400.0),
            Err(Error::InvalidWeight)
        );
        assert_eq!(
            run(array![1e307, 1e307], 10.0, 400.0),
            Err(Error::WeightOverflow)
        );
        assert!(matches!(
            run(array![1.0, 1.0], 0.0, 400.0),
            Err(Error::Value(_))
        ));
        assert!(matches!(
            run(array![1.0, 1.0], 10.0, 0.0),
            Err(Error::Value(_))
        ));

        let scores = run(array![1e300, 1e300], 10.0, 400.0).unwrap();
        assert!(scores.iter().all(|s| s.is_finite()));

        let negative = elo(
            &xs.view(),
            &ys.view(),
            &winners.view(),
            &array![1.0, 1.0].view(),
            2,
            1500.0,
            10.0,
            400.0,
            30.0,
            -1.0,
            0.5,
        );
        assert!(matches!(negative, Err(Error::Value(_))));
    }

    #[test]
    fn test_elo_ignores_self_comparisons() {
        let scores = elo(
            &array![0, 0].view(),
            &array![0, 1].view(),
            &array![Winner::X, Winner::X].view(),
            &array![1.0, 1.0].view(),
            2,
            1500.0,
            10.0,
            400.0,
            30.0,
            2.0,
            0.5,
        )
        .unwrap();
        let expected = elo(
            &array![0].view(),
            &array![1].view(),
            &array![Winner::X].view(),
            &array![1.0].view(),
            2,
            1500.0,
            10.0,
            400.0,
            30.0,
            2.0,
            0.5,
        )
        .unwrap();
        assert_eq!(scores, expected);
    }
}
