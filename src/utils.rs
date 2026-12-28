use std::cmp::Reverse;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::f64::consts::{FRAC_2_PI, FRAC_PI_2};
use std::fmt::Debug;
use std::hash::Hash;
use std::ops::AddAssign;

use ndarray::{Array1, Array2, Array3, ArrayView1, ArrayView2, Axis, Zip, s};
use num_traits::{Float, Num};

use crate::Winner;
use crate::checks::{check_elements, check_lengths, check_non_negative, check_weights};
use crate::error::Error;
use crate::warning::listing;

/// Numbers the elements from 0, as `evalica.indexing` in Python.
///
/// Every function takes the elements as these numbers, and gives them back as positions in the returned index:
///
/// ```
/// use evalica::{BradleyTerry, Comparisons, Method, Winner, utils::indexing};
///
/// let (xs, ys, index) = indexing(
///     &["pizza", "burger", "pizza", "burger"],
///     &["burger", "sushi", "sushi", "pizza"],
///     None,
/// )?;
/// let winners = [Winner::X, Winner::Y, Winner::Draw, Winner::X];
/// let comparisons = Comparisons::new(&xs, &ys, &winners, index.len());
/// let fit = Method::from(BradleyTerry::default()).fit(&comparisons)?;
///
/// assert_eq!(index, ["pizza", "burger", "sushi"]);
/// assert_eq!(format!("{:.3}", fit.expanded()), "[0.855, 0.558, 2.096]"); // in the order of the index
/// # Ok::<(), evalica::Error>(())
/// ```
///
/// # Arguments
///
/// * `xs` - The first element of each comparison.
/// * `ys` - The second element of each comparison.
/// * `index` - All the elements that may be compared; by default, those of `xs` and then `ys` as they appear.
///
/// # Returns
///
/// The numbers of `xs`, those of `ys`, and the index.
///
/// # Errors
///
/// Returns an error if the index has an element twice or lacks one of `xs` and `ys`.
pub fn indexing<I: Clone + Debug + Eq + Hash>(
    xs: &[I],
    ys: &[I],
    index: Option<&[I]>,
) -> Result<(Vec<usize>, Vec<usize>, Vec<I>), Error> {
    let mut labels = Vec::new();
    let mut numbers = HashMap::new();
    let mut repeated = Vec::new();

    for label in index.map_or_else(|| xs.iter().chain(ys), |index| index.iter().chain(&[])) {
        if let Entry::Vacant(entry) = numbers.entry(label) {
            entry.insert(labels.len());
            labels.push(label.clone());
        } else if index.is_some() && !repeated.contains(&label) {
            repeated.push(label);
        }
    }

    if !repeated.is_empty() {
        return Err(Error::Value(format!(
            "index must have unique labels; repeated: {}",
            listing(&repeated)
        )));
    }

    let number = |label: &I| {
        numbers
            .get(label)
            .copied()
            .ok_or_else(|| Error::Value(format!("index has no {label:?}")))
    };
    let xs = xs.iter().map(number).collect::<Result<_, _>>()?;
    let ys = ys.iter().map(number).collect::<Result<_, _>>()?;

    Ok((xs, ys, labels))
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
) -> Result<(Array2<A>, Array2<A>), Error>
where
    A: Num + Copy + AddAssign,
{
    check_lengths([xs.len(), ys.len(), winners.len(), weights.len()])?;
    check_elements(xs, total)?;
    check_elements(ys, total)?;

    let mut outcomes = Array3::zeros((3, total, total));

    Zip::from(xs)
        .and(ys)
        .and(winners)
        .and(weights)
        .for_each(|&x, &y, &winner, &weight| {
            outcomes[[winner as usize, x, y]] += weight;
        });

    let outcome = |winner: Winner| outcomes.index_axis(Axis(0), winner as usize);
    let wins = &outcome(Winner::X) + &outcome(Winner::Y).t();
    let ties = &outcome(Winner::Draw) + &outcome(Winner::Draw).t();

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
/// A 2D array of pairwise scores.
///
/// # Errors
///
/// Returns an error if a score is not finite and positive.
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

/// The weighted win and tie matrices of the elements compared with at least one other element.
#[derive(Debug)]
pub struct Compared {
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
pub fn compared(
    xs: &ArrayView1<usize>,
    ys: &ArrayView1<usize>,
    winners: &ArrayView1<Winner>,
    weights: &ArrayView1<f64>,
    total: usize,
    win_weight: f64,
    tie_weight: f64,
) -> Result<Compared, Error> {
    check_non_negative("win_weight", win_weight)?;
    check_non_negative("tie_weight", tie_weight)?;

    check_weights(weights)?;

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

    Ok(Compared {
        wins,
        ties,
        present,
    })
}

/// The smallest share of the comparisons of a group of elements that must be with the other elements.
///
/// The iterations of Bradley–Terry and Newman move the scores of a group by about this share per cycle,
/// so with less, they stop at the default tolerance of 1e-6 before the group gets to its place.
pub const WEAK_LINK: f64 = 1e-5;

/// Splits the elements into the groups that were hardly compared with each other; `matrix[[i, j]]` are the wins of `i`.
///
/// The scores of Bradley–Terry and Newman can be found when there is one group.
/// The smoothing counts as comparisons of every element with one more element.
#[must_use]
pub fn weakly_linked(matrix: &ArrayView2<f64>, smoothing: f64) -> Vec<Vec<usize>> {
    let n = matrix.nrows();
    let mut links = Array2::from_elem((n + 1, n + 1), smoothing);
    links
        .slice_mut(s![..n, ..n])
        .assign(&(matrix + &matrix.t()));
    links[[n, n]] = 0.0;

    let mut volumes = links.sum_axis(Axis(1));
    let mut members: Vec<Vec<usize>> = (0..=n).map(|i| vec![i]).collect();
    let mut left: Vec<usize> = (0..=n).collect();
    let mut groups = Vec::new();

    // Kannan, Vempala, and Vetta (2004), <https://doi.org/10.1145/990308.990313>: the conductance of a group is
    // the share of its comparisons that are with the others. The smallest group joins the one it was compared with most.
    while let Some(position) =
        (0..left.len()).min_by(|&a, &b| volumes[left[a]].total_cmp(&volumes[left[b]]))
    {
        let smallest = left.remove(position);
        let mut group = std::mem::take(&mut members[smallest]);
        let mut link = links.row(smallest).to_owned();
        links.row_mut(smallest).fill(0.0);
        links.column_mut(smallest).fill(0.0);

        let closest = left.iter().copied().reduce(|best, other| {
            if link[other] > link[best] {
                other
            } else {
                best
            }
        });

        match closest {
            Some(closest) if link.sum() > WEAK_LINK * volumes[smallest] => {
                link[closest] = 0.0;
                links.row_mut(closest).zip_mut_with(&link, |x, y| *x += y);
                links
                    .column_mut(closest)
                    .zip_mut_with(&link, |x, y| *x += y);
                volumes[closest] += volumes[smallest];
                members[closest].append(&mut group);
            }
            _ => {
                group.retain(|&i| i < n);
                group.sort_unstable();
                groups.push(group);
            }
        }
    }

    groups.retain(|group| !group.is_empty());
    groups.sort_unstable();
    groups
}

/// Splits the elements into the strongly connected groups of the graph where `i → j` when `matrix[[i, j]] > 0`.
///
/// A group comes before every group it reaches, as those that reach the most groups come first;
/// groups that reach equally many come by their smallest element. The scores of
/// Bradley–Terry, Newman, and the eigenvector method exist only when there is one group.
#[must_use]
pub fn separation(matrix: &ArrayView2<f64>) -> Vec<Vec<usize>> {
    let n = matrix.nrows();
    // Warshall (1962), A Theorem on Boolean Matrices: reach[[i, j]] when j can be reached from i.
    let mut reach = Array2::from_shape_fn((n, n), |(i, j)| i == j || matrix[[i, j]] > 0.0);

    for k in 0..n {
        let through = reach.row(k).to_owned();

        for mut row in reach.rows_mut() {
            if row[k] {
                row.zip_mut_with(&through, |reached, &onward| *reached |= onward);
            }
        }
    }

    let leaders: Vec<usize> = (0..n)
        .map(|i| {
            (0..n)
                .find(|&j| reach[[i, j]] && reach[[j, i]])
                .unwrap_or(i)
        })
        .collect();
    let heads: Vec<usize> = (0..n).filter(|&i| leaders[i] == i).collect();
    let reached = |head: usize| heads.iter().filter(|&&other| reach[[head, other]]).count();
    let mut order = heads.clone();
    order.sort_by_key(|&head| (Reverse(reached(head)), head));

    order
        .into_iter()
        .map(|head| (0..n).filter(|&i| leaders[i] == head).collect())
        .collect()
}

/// Whether some cycle of results has more wins than ties, so the tie parameter of tied elements is finite.
///
/// A cycle follows a win from the winner to the loser and a tie either way.
#[must_use]
pub fn tie_parameter_exists(win_matrix: &ArrayView2<f64>, tie_matrix: &ArrayView2<f64>) -> bool {
    let n = win_matrix.nrows();

    if (0..n).any(|i| (0..i).any(|j| win_matrix[[i, j]] > 0.0 && win_matrix[[j, i]] > 0.0)) {
        return true;
    }

    // Albert and Anderson (1984), doi:10.1093/biomet/71.1.1: the estimate is finite unless some direction makes no
    // result less likely. In Davidson's model, it raises log v by 1, keeps the log-scores of tied elements within 2,
    // and puts every winner at least 2 above the loser; Bellman (1958), doi:10.1090/qam/102435, finds such log-scores
    // unless a cycle of these limits is negative.
    let limits = Zip::from(win_matrix)
        .and(tie_matrix)
        .map_collect(|&wins, &ties| match (wins > 0.0, ties > 0.0) {
            (true, _) => -2.0,
            (_, true) => 2.0,
            _ => f64::INFINITY,
        });
    let mut distances = Array1::<f64>::zeros(n);

    for _ in 0..n {
        let mut shorter = distances.clone();

        for (row, &distance) in limits.rows().into_iter().zip(&distances) {
            shorter.zip_mut_with(&row, |shortest, &limit| {
                *shortest = shortest.min(distance + limit);
            });
        }

        if shorter == distances {
            return false;
        }

        distances = shorter;
    }

    true
}

/// The exactly rounded sum of finite values, as Python's `math.fsum` computes it.
///
/// Shewchuk, J.R.: Adaptive Precision Floating-Point Arithmetic and Fast Robust Geometric Predicates.
/// Discrete & Computational Geometry 18(3), 305--363 (1997). <https://doi.org/10.1007/PL00009321>
#[must_use]
#[expect(clippy::float_cmp)]
pub fn fsum(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut partials: Vec<f64> = Vec::new();

    for mut x in values {
        let mut i = 0;

        for j in 0..partials.len() {
            let mut y = partials[j];

            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }

            let hi = x + y;
            let lo = y - (hi - x);

            if lo != 0.0 {
                partials[i] = lo;
                i += 1;
            }

            x = hi;
        }

        partials.truncate(i);
        partials.push(x);
    }

    let Some(mut hi) = partials.pop() else {
        return 0.0;
    };
    let mut lo = 0.0;

    while let Some(y) = partials.pop() {
        let x = hi;
        hi = x + y;
        lo = y - (hi - x);

        if lo != 0.0 {
            break;
        }
    }

    if partials
        .last()
        .is_some_and(|&next| (lo < 0.0 && next < 0.0) || (lo > 0.0 && next > 0.0))
    {
        let y = lo * 2.0;
        let x = hi + y;

        if y == x - hi {
            hi = x;
        }
    }

    hi
}

/// The `q`-quantile of sorted values, as `numpy.quantile` computes it, interpolating from the nearer end.
///
/// Hyndman, R.J., Fan, Y.: Sample Quantiles in Statistical Packages.
/// The American Statistician 50(4), 361--365 (1996), definition 7. <https://doi.org/10.1080/00031305.1996.10473566>
///
/// # Panics
///
/// Panics if `sorted` is empty.
#[must_use]
#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn quantile(sorted: &[f64], q: f64) -> f64 {
    let index = (sorted.len() - 1) as f64 * q;
    let lo = (index.floor() as usize).min(sorted.len() - 1);
    let hi = (lo + 1).min(sorted.len() - 1);
    let gamma = index - lo as f64;
    let (a, b) = (sorted[lo], sorted[hi]);
    let difference = b - a;

    if gamma >= 0.5 {
        b - difference * (1.0 - gamma)
    } else {
        a + difference * gamma
    }
}

/// The value that Student's t with the given degrees of freedom does not exceed in absolute value
/// with the given probability, as `-scipy.special.stdtrit(degrees, (1 - probability) / 2)`.
///
/// Abramowitz, M., Stegun, I.A.: Handbook of Mathematical Functions, Equations 26.7.3 and 26.7.4 (1964):
/// for t = tan(angle) sqrt(degrees), the probability is a finite sum. It is concave in the angle, so Newton's
/// method started at 0 approaches the solution from below. The sum has as many terms as half the degrees of freedom,
/// so from 1,000 of them the quantile comes from its expansion around the normal one, Equation 26.7.5, whose
/// first omitted term is then below 1e-11 of the quantile up to a normal one of 6, a probability of 1 - 2e-9.
#[must_use]
pub fn student_quantile(degrees: usize, probability: f64) -> f64 {
    if degrees >= 1_000 {
        let z = ndtri(0.5 + probability / 2.0);
        let terms = [
            z,
            z * polynomial(&[1.0, 1.0], z * z) / 4.0,
            z * polynomial(&[3.0, 16.0, 5.0], z * z) / 96.0,
            z * polynomial(&[-15.0, 17.0, 19.0, 3.0], z * z) / 384.0,
            z * polynomial(&[-945.0, -1920.0, 1482.0, 776.0, 79.0], z * z) / 92160.0,
        ];
        return polynomial(&terms, 1.0 / degrees as f64);
    }

    let mut angle = 0.0_f64;

    loop {
        let (sin, cos) = angle.sin_cos();
        let (mut sum, mut slope, mut power, first) = if degrees % 2 == 1 {
            (angle * FRAC_2_PI, FRAC_2_PI, 1.0, 1)
        } else {
            (sin, 1.0, cos, 2)
        };

        for j in (first..degrees).step_by(2) {
            sum += slope * sin * power * cos / j as f64;
            slope *= (j + 1) as f64 / j as f64;
            power *= cos * cos;
        }

        let next = (angle + (probability - sum) / (slope * power)).min(FRAC_PI_2);

        if next.is_nan() || next <= angle * (1.0 + f64::EPSILON) {
            return angle.tan() * (degrees as f64).sqrt();
        }

        angle = next;
    }
}

/// The probability that Student's t with the given degrees of freedom does not exceed `t`, as `scipy.special.stdtr`.
///
/// Abramowitz, M., Stegun, I.A.: Handbook of Mathematical Functions, Equations 26.7.3 and 26.7.4 (1964), as in
/// [`student_quantile`]. The finite sum is the start of a series that adds up to 1, so the rest of the series is
/// the probability of the tails, which keeps its precision where 1 minus the sum has none.
#[must_use]
pub fn student_cdf(degrees: usize, t: f64) -> f64 {
    let angle = t.abs().atan2((degrees as f64).sqrt());
    let (sin, cos) = angle.sin_cos();
    let (mut inside, mut term, first) = if degrees % 2 == 1 {
        (angle * FRAC_2_PI, FRAC_2_PI * sin * cos, 1)
    } else {
        (sin, sin * cos * cos / 2.0, 2)
    };
    let mut next = |j: usize| {
        let value = term;
        term *= cos * cos * (j + 1) as f64 / (j + 2) as f64;
        value
    };

    for j in (first..degrees).step_by(2) {
        inside += next(j);
    }

    let outside = if inside < 0.9 {
        1.0 - inside
    } else {
        let mut sum = 0.0;

        for j in (first.max(degrees)..).step_by(2) {
            let value = next(j);
            sum += value;

            if value <= sum * f64::EPSILON {
                break;
            }
        }

        sum
    };

    if t < 0.0 {
        outside / 2.0
    } else {
        1.0 - outside / 2.0
    }
}

fn polynomial(coefficients: &[f64], x: f64) -> f64 {
    coefficients
        .iter()
        .rev()
        .fold(0.0, |value, &coefficient| value * x + coefficient)
}

/// The quantile function of the standard normal distribution, as `scipy.special.ndtri`.
///
/// Wichura, M.J.: Algorithm AS 241: The Percentage Points of the Normal Distribution.
/// Journal of the Royal Statistical Society. Series C (Applied Statistics) 37(3), 477--484 (1988).
/// <https://doi.org/10.2307/2347330>
#[must_use]
#[expect(clippy::excessive_precision)]
pub fn ndtri(p: f64) -> f64 {
    const A: [f64; 8] = [
        3.3871328727963666080e0,
        1.3314166789178437745e+2,
        1.9715909503065514427e+3,
        1.3731693765509461125e+4,
        4.5921953931549871457e+4,
        6.7265770927008700853e+4,
        3.3430575583588128105e+4,
        2.5090809287301226727e+3,
    ];
    const B: [f64; 8] = [
        1.0,
        4.2313330701600911252e+1,
        6.8718700749205790830e+2,
        5.3941960214247511077e+3,
        2.1213794301586595867e+4,
        3.9307895800092710610e+4,
        2.8729085735721942674e+4,
        5.2264952788528545610e+3,
    ];
    const C: [f64; 8] = [
        1.42343711074968357734e0,
        4.63033784615654529590e0,
        5.76949722146069140550e0,
        3.64784832476320460504e0,
        1.27045825245236838258e0,
        2.41780725177450611770e-1,
        2.27238449892691845833e-2,
        7.74545014278341407640e-4,
    ];
    const D: [f64; 8] = [
        1.0,
        2.05319162663775882187e0,
        1.67638483018380384940e0,
        6.89767334985100004550e-1,
        1.48103976427480074590e-1,
        1.51986665636164571966e-2,
        5.47593808499534494600e-4,
        1.05075007164441684324e-9,
    ];
    const E: [f64; 8] = [
        6.65790464350110377720e0,
        5.46378491116411436990e0,
        1.78482653991729133580e0,
        2.96560571828504891230e-1,
        2.65321895265761230930e-2,
        1.24266094738807843860e-3,
        2.71155556874348757815e-5,
        2.01033439929228813265e-7,
    ];
    const F: [f64; 8] = [
        1.0,
        5.99832206555887937690e-1,
        1.36929880922735805310e-1,
        1.48753612908506148525e-2,
        7.86869131145613259100e-4,
        1.84631831751005468180e-5,
        1.42151175831644588870e-7,
        2.04426310338993978564e-15,
    ];

    let q = p - 0.5;

    if q.abs() <= 0.425 {
        let r = 0.180625 - q * q;
        return q * polynomial(&A, r) / polynomial(&B, r);
    }

    let r = (-(if q < 0.0 { p } else { 1.0 - p }).ln()).sqrt();
    let value = if r <= 5.0 {
        polynomial(&C, r - 1.6) / polynomial(&D, r - 1.6)
    } else {
        polynomial(&E, r - 5.0) / polynomial(&F, r - 5.0)
    };

    if q < 0.0 { -value } else { value }
}

/// The data that the tests of several modules share.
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
    use super::{
        Array2, Error, Winner, compared, fsum, indexing, matrices, ndtri, pairwise_scores,
        quantile, separation, student_cdf, student_quantile, tie_parameter_exists, weakly_linked,
    };

    #[test]
    fn test_fsum() {
        assert_eq!(fsum([0.1; 10]), 1.0);
        assert_eq!(
            fsum([1e100, 1.0, -1e100, 1e-100, 1e50, -1.0, -1e50]),
            1e-100
        );
        assert_eq!(fsum([1.0, 1e-16, 1e-16]), 1.0000000000000002);
        assert_eq!(fsum([]), 0.0);
    }

    #[test]
    fn test_ndtri() {
        assert!((ndtri(0.975) - 1.959_963_984_540_054).abs() < 1e-15);
        assert!((ndtri(0.025) + 1.959_963_984_540_054).abs() < 1e-15);
        assert!((ndtri(1e-20) + 9.262_340_089_798_409).abs() < 1e-13);
        assert!(ndtri(0.5).abs() < f64::EPSILON);
    }

    #[test]
    fn test_student_quantile() {
        for (degrees, probability, expected) in [
            (1, 0.95, 12.706_204_736_174_694),
            (2, 0.95, 4.302_652_729_749_462),
            (3, 0.5, 0.764_892_328_404_344),
            (10, 0.95, 2.228_138_851_986_274),
            (39, 0.99, 2.707_913_183_517_662),
            (1000, 0.999, 3.300_282_648_423_913),
        ] {
            let actual = student_quantile(degrees, probability);
            assert!((actual / expected - 1.0).abs() < 1e-12);
        }

        // scipy.special.stdtrit, on both sides of the switch to the expansion
        for (degrees, probability, expected) in [
            (999, 0.95, 1.962_341_461_133_449),
            (1_000, 0.95, 1.962_339_080_826_408),
            (999, 0.99999, 4.439_949_347_651_796),
            (1_000, 0.99999, 4.439_926_468_839_977),
        ] {
            let actual = student_quantile(degrees, probability);
            assert!((actual / expected - 1.0).abs() < 1e-11);
        }

        assert!(student_quantile(1, 1.0 - f64::EPSILON / 2.0).is_finite());
        assert!(student_quantile(1_000_000, 1e-300) >= 0.0);
        assert!((student_quantile(1_000_000, 0.95) - 1.959_966).abs() < 1e-6);
    }

    #[test]
    fn test_student_cdf() {
        // scipy.special.stdtr
        for (degrees, t, expected) in [
            (1, -1.0, 0.25),
            (2, 0.5, 0.666_666_666_666_666_6),
            (4, 0.0, 0.5),
            (5, 3.0, 0.984_950_376_051_268_7),
            (29, -2.0, 0.027_471_818_591_483_59),
            (30, -40.0, 6.863_022_597_203_209e-28),
            (200, -30.0, 2.862_080_604_413_926_5e-76),
            (999, -1.96, 0.025_136_731_366_905_023),
            (10_000, -0.01, 0.496_010_743_424_677_9),
        ] {
            let actual = student_cdf(degrees, t);
            assert!((actual / expected - 1.0).abs() < 1e-12, "{degrees} {t}");
        }

        for degrees in [1, 2, 7, 100, 999] {
            for probability in [0.1, 0.5, 0.95, 0.999] {
                let t = student_quantile(degrees, probability);
                let actual = student_cdf(degrees, t) - student_cdf(degrees, -t);
                assert!((actual - probability).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn test_quantile() {
        let sorted = [1.0, 2.0, 4.0, 8.0];
        assert_eq!(quantile(&sorted, 0.0), 1.0);
        assert_eq!(quantile(&sorted, 0.5), 3.0);
        assert_eq!(quantile(&sorted, 0.9), 6.800000000000001);
        assert_eq!(quantile(&sorted, 1.0), 8.0);
    }
    use ndarray::{Array1, ArrayView1, array};

    #[test]
    fn test_indexing() {
        let (xs, ys) = (["b", "a", "b"], ["a", "c", "b"]);

        assert_eq!(
            indexing(&xs, &ys, None),
            Ok((vec![0, 1, 0], vec![1, 2, 0], vec!["b", "a", "c"]))
        );
        assert_eq!(
            indexing(&xs, &ys, Some(&["a", "b", "c", "d"])),
            Ok((vec![1, 0, 1], vec![0, 2, 1], vec!["a", "b", "c", "d"]))
        );

        for (index, message) in [
            (
                ["a", "b", "a"],
                "index must have unique labels; repeated: [\"a\"]",
            ),
            (["a", "b", "d"], "index has no \"c\""),
        ] {
            assert_eq!(
                indexing(&xs, &ys, Some(&index)),
                Err(Error::Value(message.to_owned()))
            );
        }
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

    #[test]
    fn test_compared_drops_absent() {
        let xs = array![0, 1, 2];
        let ys = array![1, 0, 3];
        let winners = array![Winner::X, Winner::X, Winner::Draw];
        let weights = array![1.0, 1.0, 1.0];

        let result = compared(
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
    fn test_compared_errors() {
        let xs = array![0, 0];
        let ys = array![1, 1];
        let winners = array![Winner::X, Winner::X];

        let overflow = compared(
            &xs.view(),
            &ys.view(),
            &winners.view(),
            &ArrayView1::from(&[1e308, 1e308]),
            2,
            1.0,
            0.5,
        );
        assert!(matches!(overflow, Err(Error::WeightOverflow)));

        let negative = compared(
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
    fn test_weakly_linked() {
        let of = |link: f64, smoothing: f64| {
            let matrix = array![
                [0.0, 2.0, link, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [link, 0.0, 0.0, 1.0],
                [0.0, 0.0, 3.0, 0.0],
            ];
            weakly_linked(&matrix.view(), smoothing)
        };

        assert_eq!(of(1e-6, 0.0), vec![vec![0, 1], vec![2, 3]]);
        assert_eq!(of(1e-4, 0.0), vec![vec![0, 1, 2, 3]]);
        assert_eq!(of(0.0, 1e-9), vec![vec![0, 1], vec![2, 3]]);
        assert_eq!(of(0.0, 1.0), vec![vec![0, 1, 2, 3]]);
        assert_eq!(weakly_linked(&Array2::zeros((0, 0)).view(), 0.0).len(), 0);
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

    #[test]
    fn test_tie_parameter_exists() {
        let none = Array2::<f64>::zeros((3, 3));
        let tied = array![[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let cycle = array![[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]];
        let chain = array![[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]];
        let pair = array![[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let exists = |wins: &Array2<f64>| tie_parameter_exists(&wins.view(), &tied.view());

        assert!(exists(&cycle) && exists(&chain) && exists(&pair));

        // One win and one tie are as many wins as ties, and without wins, every cycle has only ties.
        let win = array![[0.0, 5.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        assert!(!exists(&win) && !exists(&none));
    }
}
