use std::cmp::Reverse;

use ndarray::{Array2, ArrayView1, ArrayView2, Axis};
use num_traits::Float;

use crate::Winner;
use crate::error::Error;
use crate::utils::matrices;

/// Whether a value is finite and non-negative, as every weight must be.
pub fn is_non_negative<A: Float>(value: A) -> bool {
    value.is_finite() && value >= A::zero()
}

/// Checks that an option is finite and non-negative.
///
/// # Errors
///
/// Returns an error naming the option if it is negative or not finite.
pub fn check_non_negative<A: Float>(name: &str, value: A) -> Result<(), Error> {
    if is_non_negative(value) {
        Ok(())
    } else {
        Err(Error::Value(format!(
            "{name} must be finite and non-negative"
        )))
    }
}

/// Checks that the convergence tolerance is finite and positive.
///
/// # Errors
///
/// Returns an error if the tolerance is not positive or not finite.
pub fn check_tolerance<A: Float>(tolerance: A) -> Result<(), Error> {
    if tolerance.is_finite() && tolerance > A::zero() {
        Ok(())
    } else {
        Err(Error::Value(
            "tolerance must be finite and positive".to_owned(),
        ))
    }
}

/// Checks that the damping factor is between 0 and 1.
///
/// # Errors
///
/// Returns an error if the damping factor is outside [0, 1] or not a number.
pub fn check_damping(damping: f64) -> Result<(), Error> {
    if (0.0..=1.0).contains(&damping) {
        Ok(())
    } else {
        Err(Error::Value("damping must be between 0 and 1".to_owned()))
    }
}

/// The weighted win and tie matrices of the elements compared with at least one other element.
#[derive(Debug)]
pub struct Support {
    /// The weighted wins between the present elements.
    pub wins: Array2<f64>,
    /// The weighted ties between the present elements.
    pub ties: Array2<f64>,
    /// Whether every element of the index is present.
    pub present: Vec<bool>,
}

/// Builds the weighted win and tie matrices of the elements compared with at least one other element.
///
/// Comparisons of an element with itself are ignored.
///
/// # Errors
///
/// Returns an error if the inputs mismatch, a weight is negative or not finite, or the weights overflow when summed.
#[allow(clippy::too_many_arguments)]
pub fn support(
    xs: &ArrayView1<usize>,
    ys: &ArrayView1<usize>,
    winners: &ArrayView1<Winner>,
    weights: &ArrayView1<f64>,
    total: usize,
    win_weight: f64,
    tie_weight: f64,
) -> Result<Support, Error> {
    check_non_negative("win_weight", win_weight)?;
    check_non_negative("tie_weight", tie_weight)?;

    if !weights.iter().all(|&weight| is_non_negative(weight)) {
        return Err(Error::InvalidWeight);
    }

    let (mut wins, mut ties) = matrices(xs, ys, winners, weights, total)?;

    wins.diag_mut().fill(0.0);
    ties.diag_mut().fill(0.0);
    wins.mapv_inplace(|w| win_weight * w);
    ties.mapv_inplace(|t| tie_weight * t);

    let mut present = vec![false; total];

    for ((i, j), &w) in wins.indexed_iter() {
        if w > 0.0 || ties[[i, j]] > 0.0 {
            present[i] = true;
            present[j] = true;
        }
    }

    let kept: Vec<usize> = (0..total).filter(|&i| present[i]).collect();
    let wins = wins.select(Axis(0), &kept).select(Axis(1), &kept);
    let ties = ties.select(Axis(0), &kept).select(Axis(1), &kept);
    let matrix = &wins + &ties;

    let finite = |axis| matrix.sum_axis(axis).iter().all(|x| x.is_finite());

    if !finite(Axis(0)) || !finite(Axis(1)) {
        return Err(Error::WeightOverflow);
    }

    Ok(Support {
        wins,
        ties,
        present,
    })
}

/// Splits the elements into the strongly connected groups of the graph where `i → j` when `matrix[[i, j]] > 0`.
///
/// A group comes before every group it reaches, so the first group won against the rest;
/// groups that do not reach each other come by their smallest element. The scores of
/// Bradley–Terry, Newman, and the eigenvector method exist only when there is one group.
#[must_use]
pub fn separation(matrix: &ArrayView2<f64>) -> Vec<Vec<usize>> {
    let n = matrix.nrows();
    let edge = |i: usize, j: usize| matrix[[i, j]] > 0.0;

    let mut visited = vec![false; n];
    let mut finished = Vec::with_capacity(n);

    for start in 0..n {
        if visited[start] {
            continue;
        }

        visited[start] = true;
        let mut stack = vec![(start, 0)];

        while let Some(&(i, from)) = stack.last() {
            let top = stack.len() - 1;

            if let Some(j) = (from..n).find(|&j| !visited[j] && edge(i, j)) {
                stack[top].1 = j + 1;
                visited[j] = true;
                stack.push((j, 0));
            } else {
                finished.push(i);
                stack.pop();
            }
        }
    }

    let mut component = vec![usize::MAX; n];
    let mut n_groups = 0;

    for &start in finished.iter().rev() {
        if component[start] != usize::MAX {
            continue;
        }

        component[start] = n_groups;
        let mut stack = vec![start];

        while let Some(i) = stack.pop() {
            for (j, group) in component.iter_mut().enumerate() {
                if *group == usize::MAX && edge(j, i) {
                    *group = n_groups;
                    stack.push(j);
                }
            }
        }

        n_groups += 1;
    }

    let mut groups = vec![Vec::new(); n_groups];

    for (i, &group) in component.iter().enumerate() {
        groups[group].push(i);
    }

    if n_groups < 2 {
        return groups;
    }

    let reach: Vec<usize> = groups
        .iter()
        .map(|group| {
            let mut seen = vec![false; n];
            let mut stack = vec![group[0]];
            seen[group[0]] = true;

            while let Some(i) = stack.pop() {
                for (j, s) in seen.iter_mut().enumerate() {
                    if !*s && edge(i, j) {
                        *s = true;
                        stack.push(j);
                    }
                }
            }

            let mut reached = vec![false; n_groups];

            for (j, &s) in seen.iter().enumerate() {
                reached[component[j]] |= s;
            }

            reached.iter().filter(|&&r| r).count()
        })
        .collect();

    let mut order: Vec<usize> = (0..n_groups).collect();
    order.sort_by_key(|&group| (Reverse(reach[group]), groups[group][0]));
    order
        .into_iter()
        .map(|group| groups[group].clone())
        .collect()
}

#[cfg(test)]
mod tests {
    use ndarray::{ArrayView1, array};

    use super::{Error, separation, support};
    use crate::Winner;

    #[test]
    fn test_support_drops_absent() {
        let xs = array![0, 1, 2];
        let ys = array![1, 0, 3];
        let winners = array![Winner::X, Winner::X, Winner::Draw];
        let weights = array![1.0, 1.0, 1.0];

        let result = support(
            &xs.view(),
            &ys.view(),
            &winners.view(),
            &weights.view(),
            4,
            1.0,
            0.0,
        )
        .unwrap();

        assert_eq!(result.present, vec![true, true, false, false]);
        assert_eq!(result.wins, array![[0.0, 1.0], [1.0, 0.0]]);
    }

    #[test]
    fn test_support_errors() {
        let xs = array![0, 0];
        let ys = array![1, 1];
        let winners = array![Winner::X, Winner::X];

        let overflow = support(
            &xs.view(),
            &ys.view(),
            &winners.view(),
            &ArrayView1::from(&[1e308, 1e308]),
            2,
            1.0,
            0.5,
        );
        assert!(matches!(overflow, Err(Error::WeightOverflow)));

        let negative = support(
            &xs.view(),
            &ys.view(),
            &winners.view(),
            &ArrayView1::from(&[1.0, -1.0]),
            2,
            1.0,
            0.5,
        );
        assert!(matches!(negative, Err(Error::InvalidWeight)));
    }

    #[test]
    fn test_separation() {
        let chain = array![
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ];
        assert_eq!(
            separation(&chain.view()),
            vec![vec![2], vec![0, 1], vec![3]]
        );

        let cycle = array![[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]];
        assert_eq!(separation(&cycle.view()), vec![vec![0, 1, 2]]);
    }
}
