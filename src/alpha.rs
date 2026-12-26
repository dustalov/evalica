//! Implements Krippendorff's alpha for inter-rater reliability.
//!
//! Krippendorff's alpha is a statistical measure of the agreement achieved when coding a set
//! of units. Unlike many other reliability coefficients, it generalizes across different
//! measurement scales (nominal, ordinal, interval, ratio) and can handle missing data.
//!
//! # References
//!
//! - Krippendorff, K. (2018). *Content Analysis: An Introduction to Its Methodology*.
//!   Sage Publications, Thousand Oaks, CA.
//! - Krippendorff, K. (2006). [*Bootstrapping Distributions for Krippendorff’s Alpha*][boot-algo].
//! - Zapf, A., Castell, S., Morawietz, L., Karch, A. (2016). [*Measuring inter-rater reliability for nominal
//!   data – which coefficients and confidence intervals are appropriate?*][zapf]
//!   BMC Medical Research Methodology 16, 93.
//! - Gwet, K. L. (2015). *On Krippendorff's Alpha Coefficient*.
//! - Hughes, J. (2022). [*Toward improved inference for Krippendorff's Alpha agreement coefficient*][hughes].
//!
//! [boot-algo]: https://www.asc.upenn.edu/sites/default/files/2021-03/Algorithm%20for%20Bootstrapping%20a%20Distribution%20of%20Alpha.pdf
//! [zapf]: https://doi.org/10.1186/s12874-016-0200-9
//! [hughes]: https://arxiv.org/abs/2210.13265

use crate::checks::{check_confidence_level, is_non_negative};
use crate::clusters::{Entry, count_clusters};
use crate::error::Error;
use crate::method::Interval;
use crate::utils::student_quantile;

use ndarray::{Array1, Array2, ArrayBase, ArrayView1, ArrayView2, CowArray, Data, Ix1};
use std::collections::{BTreeMap, BTreeSet};
use std::str::FromStr;

/// The distance between two different ratings: finite, non-negative, and used as it is, not squared.
pub type DistanceFunc = fn(f64, f64) -> f64;
const MIN_RATERS: usize = 2;
/// A standard error this small, relative to 1 - alpha, is a rounding error.
const EQUAL_INFLUENCE: f64 = 1e-12;

/// Distance metric type for Krippendorff's alpha.
///
/// When the ratings are sets of labels, the distance can be MASI
/// ([Passonneau, 2006](https://aclanthology.org/L06-1392/)):
///
/// ```
/// use evalica::{alpha::{Distance, alpha_from_factorized}, ndarray::{Array2, array}};
/// use std::collections::BTreeSet;
///
/// fn masi(left: &BTreeSet<&str>, right: &BTreeSet<&str>) -> f64 {
///     let shared = left.intersection(right).count() as f64 / left.union(right).count() as f64;
///
///     if left == right {
///         0.0
///     } else if left.is_subset(right) || right.is_subset(left) {
///         1.0 - 2.0 / 3.0 * shared
///     } else {
///         1.0 - 1.0 / 3.0 * shared
///     }
/// }
///
/// // one row per unit, one column per rater: the index of the rating in `labels`, or -1 if missing
/// let codes = array![[0, 1], [1, 1], [2, 2], [3, 3], [0, 0], [2, 4]];
/// let labels = ["rude", "rude spam", "spam", "off-topic", "off-topic spam"]
///     .map(|label| label.split(' ').collect::<BTreeSet<_>>());
/// let values = [0.0, 1.0, 2.0, 3.0, 4.0]; // only their number matters here
///
/// let distances = Array2::from_shape_fn((5, 5), |(i, j)| masi(&labels[i], &labels[j]));
///
/// let (nominal, ..) = alpha_from_factorized(&codes.view(), &values, Distance::Nominal)?;
/// let (custom, ..) = alpha_from_factorized(&codes.view(), &values, Distance::CustomMatrix(distances))?;
///
/// assert_eq!(format!("{nominal:.3} {custom:.3}"), "0.607 0.694");
/// # Ok::<(), evalica::Error>(())
/// ```
#[derive(Clone, Debug)]
pub enum Distance {
    /// The ratings are equal or not.
    Nominal,
    /// The ratings have an order, and the distance counts the ratings between them.
    Ordinal,
    /// The squared difference of the ratings.
    Interval,
    /// The squared difference of the ratings relative to their sum.
    Ratio,
    /// A function of two ratings. The distance from a rating to itself is 0, and if the function is not symmetric,
    /// alpha uses the mean of both directions.
    CustomFunc(DistanceFunc),
    /// The distances between the unique values, by their indices, as [`Distance::CustomFunc`] would give them;
    /// for ratings that are not numbers, and for a closure that captures variables.
    CustomMatrix(Array2<f64>),
}

impl FromStr for Distance {
    type Err = Error;

    fn from_str(name: &str) -> Result<Self, Error> {
        match name {
            "nominal" => Ok(Self::Nominal),
            "ordinal" => Ok(Self::Ordinal),
            "interval" => Ok(Self::Interval),
            "ratio" => Ok(Self::Ratio),
            _ => Err(Error::UnknownDistance(name.to_owned())),
        }
    }
}

/// Factorize values in the data matrix, mapping unique values to integer codes.
///
/// # Arguments
///
/// * `data` - 2D array where NaN represents missing values
///
/// # Returns
///
/// A tuple of (`coded_matrix`, `unique_values`) where missing values are coded as `-1`.
fn factorize_values(data: &ArrayView2<f64>) -> (Array2<i64>, Vec<f64>) {
    let mut unique_values: Vec<f64> = data.iter().copied().filter(|v| !v.is_nan()).collect();
    unique_values.sort_unstable_by(f64::total_cmp);
    unique_values.dedup();

    let coded = data.mapv(|value| {
        if value.is_nan() {
            -1
        } else {
            let position = unique_values.partition_point(|&unique| unique < value);
            i64::try_from(position).expect("index should fit into i64")
        }
    });

    (coded, unique_values)
}

/// The ratings of one unit: how many times it has every value, and their coincidences as `(row, column, value)`.
struct Unit {
    counts: Vec<(usize, f64)>,
    coincidences: Vec<(usize, usize, f64)>,
}

impl Unit {
    /// A unit with a single rating has no coincidences, so its rating does not count either.
    fn new(row: &ArrayView1<i64>, counts: &mut [f64]) -> Self {
        let mut present = Vec::with_capacity(row.len());

        for &val in row {
            if let Ok(val_idx) = usize::try_from(val) {
                if counts[val_idx] == 0.0 {
                    present.push(val_idx);
                }
                counts[val_idx] += 1.0;
            }
        }

        let mut counts: Vec<(usize, f64)> = present
            .into_iter()
            .map(|v| (v, std::mem::take(&mut counts[v])))
            .collect();
        let mut coincidences = Vec::new();

        // Krippendorff (2018): each unit adds its pairs of values, weighted by 1 / (m_u - 1).
        let m_u: f64 = counts.iter().map(|&(_, count)| count).sum();

        if m_u >= MIN_RATERS as f64 {
            let weight = 1.0 / (m_u - 1.0);
            coincidences.reserve_exact(counts.len() * counts.len());

            for &(a, count_a) in &counts {
                let weighted = weight * count_a;

                for &(b, count_b) in &counts {
                    let own = if a == b { weighted } else { 0.0 };
                    coincidences.push((a, b, weighted * count_b - own));
                }
            }
        } else {
            counts.clear();
        }

        Self {
            counts,
            coincidences,
        }
    }

    fn disagreement(&self, delta: &ArrayView2<f64>) -> f64 {
        self.coincidences
            .iter()
            .map(|&(a, b, value)| value * delta[[a, b]])
            .sum()
    }
}

/// Compute nominal distance matrix.
fn nominal_distance(n_unique: usize) -> Array2<f64> {
    Array2::from_shape_fn(
        (n_unique, n_unique),
        |(i, j)| if i == j { 0.0 } else { 1.0 },
    )
}

/// The ordinal ranks of the values: their cumulative midpoints.
fn midpoints(marginals: &ArrayView1<f64>) -> Array1<f64> {
    let mut cumsum = 0.0;

    marginals
        .iter()
        .map(|&n| {
            cumsum += n;
            cumsum - n / 2.0
        })
        .collect()
}

/// Compute ordinal distance matrix based on cumulative frequencies.
fn ordinal_distance(marginals: &ArrayView1<f64>) -> Array2<f64> {
    // Krippendorff (2018): the ordinal difference is the squared distance between the cumulative midpoints.
    let midpoints = midpoints(marginals);
    let n_unique = midpoints.len();
    Array2::from_shape_fn((n_unique, n_unique), |(i, j)| {
        (midpoints[i] - midpoints[j]).powi(2)
    })
}

/// Compute interval distance matrix.
fn interval_distance(unique_values: &[f64]) -> Array2<f64> {
    let n_unique = unique_values.len();
    // Krippendorff (2018): the interval difference.
    Array2::from_shape_fn((n_unique, n_unique), |(i, j)| {
        (unique_values[i] - unique_values[j]).powi(2)
    })
}

/// Compute ratio distance matrix of non-negative values; two zeros are at distance 0.
fn ratio_distance(unique_values: &[f64]) -> Array2<f64> {
    let n_unique = unique_values.len();
    // Krippendorff (2018): the ratio difference.
    Array2::from_shape_fn((n_unique, n_unique), |(i, j)| {
        let m = unique_values[i].max(unique_values[j]);
        if m == 0.0 {
            0.0
        } else {
            let (x, y) = (unique_values[i] / m, unique_values[j] / m);
            ((x - y) / (x + y)).powi(2)
        }
    })
}

/// Checks that the ratings fit the numeric distance.
///
/// The squared differences must neither overflow when summed nor all vanish. No resample has more pairs of ratings
/// than the square of `size`, the size of the coded matrix.
fn check_values(distance: &Distance, unique_values: &[f64], size: usize) -> Result<(), Error> {
    let name = match distance {
        Distance::Interval => "interval",
        Distance::Ratio => "ratio",
        _ => return Ok(()),
    };

    if let Some(value) = unique_values.iter().find(|v| !v.is_finite()) {
        return Err(Error::Value(format!(
            "the '{name}' distance requires finite ratings, got {value}"
        )));
    }

    if matches!(distance, Distance::Ratio) {
        if let Some(value) = unique_values.iter().find(|&&v| v < 0.0) {
            return Err(Error::Value(format!(
                "the 'ratio' distance requires non-negative ratings, got {value}"
            )));
        }
    } else {
        let low = unique_values.iter().copied().fold(f64::INFINITY, f64::min);
        let high = unique_values
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let span = high - low;

        if span > f64::MAX.sqrt() / size as f64 || (span > 0.0 && span < f64::MIN_POSITIVE.sqrt()) {
            return Err(Error::Value(
                "The 'interval' distance requires ratings whose squared differences fit in floating-point numbers; \
                 rescale the ratings, which does not change alpha"
                    .to_owned(),
            ));
        }
    }

    Ok(())
}

/// Sets the distance of every value to itself to 0, and checks that the custom distances are between the unique values,
/// finite, non-negative, and do not overflow when summed, as in [`check_values`].
fn check_distances(
    mut delta: Array2<f64>,
    n_unique: usize,
    size: usize,
) -> Result<Array2<f64>, Error> {
    if delta.dim() != (n_unique, n_unique) {
        return Err(Error::LengthMismatch);
    }

    delta.diag_mut().fill(0.0);

    if !delta.iter().all(|&distance| is_non_negative(distance)) {
        return Err(Error::Value(
            "a custom distance must be finite and non-negative".to_owned(),
        ));
    }

    let largest = delta.iter().copied().fold(0.0, f64::max);

    if largest > f64::MAX / size as f64 / size as f64 {
        return Err(Error::Value(
            "the distances overflow when summed; divide them all by the same number, which does not change alpha"
                .to_owned(),
        ));
    }

    Ok(delta)
}

/// Compute the expected disagreement from the coincidence marginals.
fn compute_expected_disagreement(marginals: &ArrayView1<f64>, delta: &ArrayView2<f64>) -> f64 {
    let n_total = marginals.sum();

    if n_total <= 1.0 {
        return 0.0;
    }

    // Krippendorff (2018): the expected coincidences n_c n_k / (n - 1), with n_c (n_c - 1) on the diagonal.
    let mut shares = marginals.mapv(|n_c| n_c / (n_total - 1.0));
    let mut total = 0.0;

    for (i, &n_c) in marginals.indexed_iter() {
        if n_c > 0.0 {
            let share = shares[i];
            shares[i] = (n_c - 1.0) / (n_total - 1.0);
            total += n_c * delta.row(i).dot(&shares);
            shares[i] = share;
        }
    }

    total
}

/// Alpha of the ratings with its bootstrap distribution.
#[derive(Clone, Debug, PartialEq)]
pub struct AlphaBootstrap {
    /// The alpha value.
    pub alpha: f64,
    /// The observed disagreement.
    pub observed: f64,
    /// The expected disagreement.
    pub expected: f64,
    /// Alpha of every resample; `NaN` when its ratings do not vary.
    pub distribution: Vec<f64>,
}

/// Alpha of the ratings with its closed-form confidence interval.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AlphaConfidenceInterval {
    /// The alpha value.
    pub alpha: f64,
    /// The observed disagreement.
    pub observed: f64,
    /// The expected disagreement.
    pub expected: f64,
    /// The standard error of alpha.
    pub stderr: f64,
    /// The lower bound of the confidence interval.
    pub low: f64,
    /// The upper bound of the confidence interval.
    pub high: f64,
    /// The number of clusters that have units with two or more ratings.
    pub n_clusters: usize,
    /// The number of equal clusters worth as much as these; see [`effective_clusters`].
    pub effective_clusters: usize,
}

/// The coincidences of every unit and what the distance needs to compare them.
struct Units {
    ratings: Vec<Unit>,
    /// The observed disagreement of every unit, unless the distances depend on the marginals.
    observed: Option<Vec<f64>>,
    n_unique: usize,
    /// The distances, or none for the ordinal distance, which depends on the marginals.
    delta: Option<Array2<f64>>,
}

impl Units {
    fn new(
        matrix_indices: &ArrayView2<i64>,
        unique_values: &[f64],
        distance: Distance,
    ) -> Result<Self, Error> {
        let size = matrix_indices.len();
        check_values(&distance, unique_values, size)?;

        let n_unique = unique_values.len();
        let mut counts = vec![0.0; n_unique];
        let delta = match distance {
            Distance::Nominal => Some(nominal_distance(n_unique)),
            Distance::Ordinal => None,
            Distance::Interval => Some(interval_distance(unique_values)),
            Distance::Ratio => Some(ratio_distance(unique_values)),
            Distance::CustomFunc(func) => {
                let matrix = Array2::from_shape_fn((n_unique, n_unique), |(i, j)| {
                    func(unique_values[i], unique_values[j])
                });
                Some(check_distances(matrix, n_unique, size)?)
            }
            Distance::CustomMatrix(matrix) => Some(check_distances(matrix, n_unique, size)?),
        };
        let ratings: Vec<Unit> = matrix_indices
            .rows()
            .into_iter()
            .map(|row| Unit::new(&row, &mut counts))
            .collect();

        Ok(Self {
            observed: delta.as_ref().map(|delta| {
                ratings
                    .iter()
                    .map(|unit| unit.disagreement(&delta.view()))
                    .collect()
            }),
            ratings,
            n_unique,
            delta,
        })
    }

    /// How many times every value occurs when every unit is taken the given number of times.
    fn marginals(&self, times: &ArrayView1<f64>) -> Array1<f64> {
        let mut marginals = Array1::zeros(self.n_unique);

        // Krippendorff (2018): the marginal of a value is its number of pairable ratings.
        for (unit, &times) in self.ratings.iter().zip(times) {
            for &(value, count) in &unit.counts {
                marginals[value] += times * count;
            }
        }

        marginals
    }

    /// The observed and the expected disagreement when every unit is taken the given number of times.
    fn disagreements(&self, times: &ArrayView1<f64>) -> (f64, f64) {
        let marginals = self.marginals(times);
        let delta = self.delta.as_ref().map_or_else(
            || CowArray::from(ordinal_distance(&marginals.view())),
            |delta| CowArray::from(delta.view()),
        );

        let observed = self.observed.as_ref().map_or_else(
            || {
                self.ratings
                    .iter()
                    .zip(times)
                    .map(|(unit, &times)| times * unit.disagreement(&delta.view()))
                    .sum()
            },
            |observed| {
                observed
                    .iter()
                    .zip(times)
                    .map(|(unit, times)| times * unit)
                    .sum()
            },
        );

        (
            observed,
            compute_expected_disagreement(&marginals.view(), &delta.view()),
        )
    }

    /// How much every unit changes the logarithm of the disagreement ratio, 1 - alpha.
    fn influence(&self, observed: f64, expected: f64) -> Vec<f64> {
        let marginals = self.marginals(&Array1::ones(self.ratings.len()).view());
        let n_total = marginals.sum();
        let ratio = observed / expected;
        let relative = self
            .delta
            .as_ref()
            .map_or_else(
                || CowArray::from(ordinal_distance(&marginals.view())),
                |delta| CowArray::from(delta.view()),
            )
            .mapv(|distance| distance / expected);

        // Gwet (2015), Equation (7): the linearised change of the observed and of the expected disagreement.
        let mut weights = (relative.dot(&marginals) + relative.t().dot(&marginals) - 1.0)
            .mapv(|change| -change / (n_total - 1.0));

        if self.delta.is_none() {
            // Krippendorff (2018): the ordinal ranks are the cumulative midpoints, so a unit moves them as well.
            // Derivative of sum_ck M_ck (r_c - r_k)^2 for a symmetric M: 4 sum_c dr_c (r_c sum_k M_ck - sum_k M_ck r_k).
            let midpoints = midpoints(&marginals.view());
            let mut products = Array1::<f64>::zeros(self.n_unique);

            for &(a, b, value) in self.ratings.iter().flat_map(|unit| &unit.coincidences) {
                products[a] += value * midpoints[b];
            }

            let centre = marginals.dot(&midpoints);
            let mut above = 0.0;

            for c in (0..self.n_unique).rev() {
                let observed_slope =
                    4.0 * (midpoints[c] * marginals[c] - products[c]) / expected / ratio;
                let expected_slope = 4.0 * marginals[c] * (midpoints[c] * n_total - centre)
                    / (n_total - 1.0)
                    / expected;
                let slope = observed_slope - expected_slope;

                weights[c] += above + slope / 2.0;
                above += slope;
            }
        }

        self.ratings
            .iter()
            .map(|unit| {
                unit.coincidences
                    .iter()
                    .map(|&(a, b, value)| value * (relative[[a, b]] / ratio + weights[a]))
                    .sum()
            })
            .collect()
    }

    /// The influence of every unit with two or more ratings, together with its cluster.
    /// It is zero when the raters never disagree, as every unit then changes alpha equally.
    fn clustered_influence(
        &self,
        clusters: &[usize],
        observed: f64,
        expected: f64,
    ) -> Vec<(usize, f64)> {
        let influence = if observed > 0.0 {
            self.influence(observed, expected)
        } else {
            vec![0.0; self.ratings.len()]
        };

        self.ratings
            .iter()
            .zip(clusters.iter().copied().zip(influence))
            .filter(|(unit, _)| !unit.coincidences.is_empty())
            .map(|(_, entry)| entry)
            .collect()
    }

    /// Alpha of the units as they are, with its observed and expected disagreement.
    fn alpha(&self) -> Result<(f64, f64, f64), Error> {
        let (observed, expected) = self.disagreements(&Array1::ones(self.ratings.len()).view());

        // Krippendorff (2006): without variation, alpha is 1 - 0 / 0.
        if expected <= 0.0 {
            return Err(Error::NoVariation);
        }

        Ok((1.0 - observed / expected, observed, expected))
    }
}

/// Checks that every code is missing (-1) or a value index, and that some unit has two ratings.
fn check_codes(matrix_indices: &ArrayView2<i64>, n_unique: usize) -> Result<(), Error> {
    let in_range = |code: i64| code == -1 || usize::try_from(code).is_ok_and(|i| i < n_unique);

    if !matrix_indices.iter().all(|&code| in_range(code)) {
        return Err(Error::IndexOutOfRange);
    }

    if pairable_units(matrix_indices).is_empty() {
        return Err(Error::InsufficientRatings);
    }

    Ok(())
}

/// Compute Krippendorff's alpha from factorized data.
///
/// This function calculates the inter-rater reliability coefficient &alpha; based on
/// coincidence and expected disagreement matrices, as described by Krippendorff (2018).
///
/// # Arguments
///
/// * `matrix_indices` - Coded matrix with -1 for missing values
/// * `unique_values` - Unique values corresponding to the codes
/// * `distance` - Distance metric to use
///
/// # Returns
///
/// A tuple of (`alpha`, `observed_disagreement`, `expected_disagreement`).
///
/// # Errors
///
/// Returns an error when a code is out of range, no unit has two ratings, the ratings do not vary,
/// or they do not fit the distance.
pub fn alpha_from_factorized(
    matrix_indices: &ArrayView2<i64>,
    unique_values: &[f64],
    distance: Distance,
) -> Result<(f64, f64, f64), Error> {
    check_codes(matrix_indices, unique_values.len())?;
    Units::new(matrix_indices, unique_values, distance)?.alpha()
}

/// The rows of the units with at least two ratings, the only ones that alpha counts and its bootstrap draws.
#[must_use]
pub fn pairable_units(matrix_indices: &ArrayView2<i64>) -> Vec<usize> {
    matrix_indices
        .rows()
        .into_iter()
        .enumerate()
        .filter(|(_, row)| row.iter().filter(|&&code| code >= 0).count() >= MIN_RATERS)
        .map(|(unit, _)| unit)
        .collect()
}

/// The number of the groups with a unit whose ratings differ.
#[must_use]
pub fn n_disagreeing(matrix_indices: &ArrayView2<i64>, groups: &[usize]) -> usize {
    matrix_indices
        .rows()
        .into_iter()
        .zip(groups)
        .filter(|(row, _)| {
            let mut codes = row.iter().filter(|&&code| code >= 0);
            codes
                .next()
                .is_some_and(|first| codes.any(|code| code != first))
        })
        .map(|(_, group)| group)
        .collect::<BTreeSet<_>>()
        .len()
}

/// Bootstrap Krippendorff's alpha by resampling whole units, or whole groups of them.
///
/// Zapf et al. (2016) draw the units with replacement, each with all its ratings, and compute alpha again.
/// They found that the algorithm of Krippendorff (2006), which draws single pairs of ratings and keeps
/// the expected disagreement, covers the true alpha far less often than its confidence level.
///
/// # Arguments
///
/// * `matrix_indices` - Coded matrix with -1 for missing values, one row per unit of [`pairable_units`]
/// * `unique_values` - Unique values corresponding to the codes
/// * `distance` - Distance metric to use
/// * `groups` - The group of every unit, coded from 0; without clusters, give every unit its own
/// * `resamples` - How many times every resample draws each group, as [`crate::method::resamples`] gives
///
/// # Errors
///
/// Returns an error when there are no resamples, fewer than two units or groups have two ratings, the counts
/// or the groups do not match, the ratings do not vary, or the input is invalid as in
/// [`alpha_from_factorized`].
pub fn alpha_bootstrap_from_factorized<S: Data<Elem = f64>>(
    matrix_indices: &ArrayView2<i64>,
    unique_values: &[f64],
    distance: Distance,
    groups: &[usize],
    resamples: impl IntoIterator<Item = ArrayBase<S, Ix1>>,
) -> Result<AlphaBootstrap, Error> {
    check_codes(matrix_indices, unique_values.len())?;

    if groups.len() != matrix_indices.nrows() {
        return Err(Error::LengthMismatch);
    }

    let units = Units::new(matrix_indices, unique_values, distance)?;
    let (alpha, observed, expected) = units.alpha()?;

    let present: BTreeSet<usize> = pairable_units(matrix_indices)
        .into_iter()
        .map(|unit| groups[unit])
        .collect();

    if present.len() < 2 {
        return Err(Error::InsufficientData(
            "alpha_bootstrap needs at least two units with two or more ratings, or two clusters of them".into(),
        ));
    }

    let n_groups = groups.iter().max().map_or(0, |&group| group + 1);
    let mut distribution = Vec::new();

    for resample in resamples {
        if resample.len() != n_groups {
            return Err(Error::LengthMismatch);
        }

        let times: Array1<f64> = groups.iter().map(|&group| resample[group]).collect();
        let (observed, expected) = units.disagreements(&times.view());

        distribution.push(if expected > 0.0 {
            1.0 - observed / expected
        } else {
            f64::NAN
        });
    }

    if distribution.is_empty() {
        return Err(Error::Value(
            "n_resamples must be an integer of at least 2".to_owned(),
        ));
    }

    Ok(AlphaBootstrap {
        alpha,
        observed,
        expected,
        distribution,
    })
}

/// The number of clusters of the units and the effective one, for the influence of every unit on alpha together
/// with its cluster.
fn influential_clusters(influence: &[(usize, f64)]) -> (usize, usize) {
    let mean = influence.iter().map(|(_, change)| change).sum::<f64>() / influence.len() as f64;
    count_clusters(
        influence
            .iter()
            .map(|&(cluster, change)| Entry {
                cluster,
                size: 1.0,
                amount: if (change - mean).abs() <= EQUAL_INFLUENCE {
                    0.0
                } else {
                    change - mean
                },
            })
            .collect(),
    )
}

/// The number of equal clusters worth as much for alpha as the given ones, for [`crate::checks::few_units`].
///
/// Large clusters decide the standard error alone, whatever the number of small ones, so a small number of Carter,
/// Schnepel, and Steigerwald (2017), <https://doi.org/10.1162/REST_a_00639>, is a warning. Without clusters, it is
/// the number of units with two or more ratings.
///
/// # Arguments
///
/// * `matrix_indices` - Coded matrix with -1 for missing values
/// * `unique_values` - Unique values corresponding to the codes
/// * `distance` - Distance metric to use
/// * `clusters` - The cluster of every unit; without clusters, give every unit its own
///
/// # Errors
///
/// Returns an error when the clusters do not match the units or the input is invalid as in [`alpha_from_factorized`].
pub fn effective_clusters(
    matrix_indices: &ArrayView2<i64>,
    unique_values: &[f64],
    distance: Distance,
    clusters: &[usize],
) -> Result<usize, Error> {
    check_codes(matrix_indices, unique_values.len())?;

    if clusters.len() != matrix_indices.nrows() {
        return Err(Error::LengthMismatch);
    }

    let units = Units::new(matrix_indices, unique_values, distance)?;
    let (_, observed, expected) = units.alpha()?;

    Ok(influential_clusters(&units.clustered_influence(clusters, observed, expected)).1)
}

/// Computes the closed-form confidence interval of Krippendorff's alpha.
///
/// The standard error is the linearisation of Gwet (2015), with Krippendorff's observed agreement throughout,
/// the movement of the ordinal ranks, and the changes summed within the clusters. The interval is symmetric on the
/// scale of Hughes (2022), log((1 + (n - 1) alpha) / (1 - alpha)) for n ratings per unit, and uses Student's t
/// distribution, as Hughes recommends for alpha with few units, with one degree of freedom less than there are units,
/// or clusters.
/// It has no width when the raters never disagree or every unit changes alpha equally; see [`has_no_width`].
///
/// # Arguments
///
/// * `matrix_indices` - Coded matrix with -1 for missing values
/// * `unique_values` - Unique values corresponding to the codes
/// * `distance` - Distance metric to use
/// * `clusters` - The cluster of every unit; without clusters, give every unit its own
/// * `confidence_level` - The confidence level
///
/// # Errors
///
/// Returns an error when alpha is not above -1 / (n - 1) for n ratings per unit, the confidence level is outside
/// (0, 1), the clusters do not match the units, fewer than two units or clusters have two ratings, or the input is
/// invalid as in [`alpha_from_factorized`].
pub fn alpha_confidence_interval_from_factorized(
    matrix_indices: &ArrayView2<i64>,
    unique_values: &[f64],
    distance: Distance,
    clusters: &[usize],
    confidence_level: f64,
) -> Result<AlphaConfidenceInterval, Error> {
    check_confidence_level(confidence_level)?;
    check_codes(matrix_indices, unique_values.len())?;

    if clusters.len() != matrix_indices.nrows() {
        return Err(Error::LengthMismatch);
    }

    let units = Units::new(matrix_indices, unique_values, distance)?;
    let (alpha, observed, expected) = units.alpha()?;
    let influence = units.clustered_influence(clusters, observed, expected);
    let mut changes: BTreeMap<usize, f64> = BTreeMap::new();

    for &(cluster, change) in &influence {
        *changes.entry(cluster).or_default() += change;
    }

    let (n_clusters, effective_clusters) = influential_clusters(&influence);

    if n_clusters < 2 {
        return Err(Error::InsufficientData(
            "alpha_confidence_interval needs at least two units with two or more ratings, or two clusters of them".into(),
        ));
    }

    let ratio = observed / expected;

    // Hughes (2022), Section 5.2: the average number of ratings per unit when some are missing.
    let sizes: Vec<f64> = units
        .ratings
        .iter()
        .filter(|unit| !unit.coincidences.is_empty())
        .map(|unit| unit.counts.iter().map(|(_, count)| count).sum())
        .collect();
    let n_ratings: f64 = sizes.iter().sum();
    let raters = (n_ratings - sizes.iter().map(|size| size * size).sum::<f64>() / n_ratings)
        / (sizes.len() - 1) as f64;
    let scaled = raters - (raters - 1.0) * ratio;

    if scaled.is_nan() || scaled <= 0.0 {
        return Err(Error::Value(
            "alpha has no confidence interval: alpha must be above -1 / (n - 1) for n ratings per unit".to_owned(),
        ));
    }

    let without_width = AlphaConfidenceInterval {
        alpha,
        observed,
        expected,
        stderr: 0.0,
        low: alpha,
        high: alpha,
        n_clusters,
        effective_clusters,
    };

    if ratio <= 0.0 {
        return Ok(without_width);
    }

    // Cameron and Miller (2015), Section II: sum within the clusters, with the correction C / (C - 1).
    let mean = changes.values().sum::<f64>() / n_clusters as f64;
    let squares: f64 = changes.values().map(|total| (total - mean).powi(2)).sum();
    let spread = (n_clusters as f64 / (n_clusters - 1) as f64 * squares).sqrt();

    if spread <= EQUAL_INFLUENCE {
        return Ok(without_width);
    }

    // Hughes (2022), Section 6: the interval of log(theta), where alpha = (theta - 1) / (theta + n - 1), with
    // Student's t with one degree of freedom less than there are units; Cameron and Miller (2015), Section VI: or than
    // there are clusters.
    let log_theta = (scaled / ratio).ln();
    let margin = student_quantile(n_clusters - 1, confidence_level) * spread * raters / scaled;
    let bound = |log_theta: f64| {
        1.0 - raters / (raters - 1.0) / (1.0 + (log_theta - (raters - 1.0).ln()).exp())
    };

    Ok(AlphaConfidenceInterval {
        alpha,
        observed,
        expected,
        stderr: ratio * spread,
        low: bound(log_theta - margin),
        high: bound(log_theta + margin),
        n_clusters,
        effective_clusters,
    })
}

/// Whether an interval of alpha has no width, which does not mean that alpha is certain.
#[must_use]
pub fn has_no_width(alpha: f64, stderr: f64) -> bool {
    stderr <= EQUAL_INFLUENCE * (1.0 - alpha)
}

/// The equal-tailed percentile interval of a bootstrap distribution and its standard error, without its undefined draws.
///
/// # Errors
///
/// Returns an error if the confidence level is outside (0, 1) or fewer than two draws are defined.
pub fn percentile_interval(distribution: &[f64], confidence_level: f64) -> Result<Interval, Error> {
    check_confidence_level(confidence_level)?;

    Interval::percentile(distribution.iter().copied(), confidence_level).ok_or_else(|| {
        Error::InsufficientData(
            "fewer than two resamples have an alpha; increase n_resamples".into(),
        )
    })
}

/// Compute Krippendorff's alpha.
///
/// This is a statistical measure of inter-rater reliability that generalizes several
/// known reliability coefficients. It can handle missing data and different types of
/// measurements (nominal, ordinal, interval, ratio).
///
/// # Arguments
///
/// * `data` - 2D array with units as rows and raters as columns; NaN for missing values
/// * `distance` - Distance metric to use
///
/// # Returns
///
/// A tuple of (`alpha`, `observed_disagreement`, `expected_disagreement`).
///
/// # Errors
///
/// Returns an error if no units have at least 2 ratings or the ratings do not vary.
pub fn alpha(data: &ArrayView2<f64>, distance: Distance) -> Result<(f64, f64, f64), Error> {
    let (matrix_indices, unique_values) = factorize_values(data);

    alpha_from_factorized(&matrix_indices.view(), &unique_values, distance)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::method::resamples;
    use approx::assert_abs_diff_eq as assert_approx_eq;
    use ndarray::array;

    #[test]
    fn test_factorize_values() {
        let data = array![[1.0, 2.0], [2.0, 3.0], [f64::NAN, 1.0]];
        let (coded, unique) = factorize_values(&data.view());

        assert_eq!(unique, vec![1.0, 2.0, 3.0]);
        assert_eq!(coded[[0, 0]], 0);
        assert_eq!(coded[[0, 1]], 1);
        assert_eq!(coded[[1, 0]], 1);
        assert_eq!(coded[[1, 1]], 2);
        assert_eq!(coded[[2, 0]], -1);
        assert_eq!(coded[[2, 1]], 0);

        let (coded, unique) = factorize_values(&array![[0.0, -0.0]].view());
        assert_eq!((coded, unique), (array![[0, 0]], vec![0.0]));
    }

    #[test]
    fn test_distance_from_str() {
        assert!(matches!("ratio".parse(), Ok(Distance::Ratio)));
        assert!(matches!(
            "Ratio".parse::<Distance>(),
            Err(Error::UnknownDistance(_))
        ));
    }

    #[test]
    fn test_nominal_distance() {
        let delta = nominal_distance(3);
        assert_approx_eq!(delta[[0, 0]], 0.0, epsilon = f64::EPSILON);
        assert_approx_eq!(delta[[0, 1]], 1.0, epsilon = f64::EPSILON);
        assert_approx_eq!(delta[[1, 2]], 1.0, epsilon = f64::EPSILON);
    }

    #[test]
    fn test_custom_distance() {
        let data = array![[1.0, 2.0, f64::NAN], [2.0, 3.0, 5.0], [3.0, 4.0, 3.0]];
        let run = |distance| alpha(&data.view(), distance).unwrap();

        let interval = run(Distance::Interval);
        let custom = run(Distance::CustomFunc(|left, right| (left - right).powi(2)));
        assert_approx_eq!(custom.0, interval.0, epsilon = 1e-10);
        assert_approx_eq!(custom.1, interval.1, epsilon = 1e-10);
        assert_approx_eq!(custom.2, interval.2, epsilon = 1e-10);

        let one_way = Distance::CustomFunc(|left, right| 2.0 * (left - right).max(0.0));
        let both_ways = Distance::CustomFunc(|left, right| (left - right).abs());
        assert_approx_eq!(run(one_way).0, run(both_ways).0, epsilon = 1e-10);
    }

    #[test]
    fn test_custom_distance_to_itself() {
        let data = array![[1.0, 2.0], [2.0, 2.0], [1.0, 1.0]];
        let run = |itself| {
            let matrix = array![[itself, 1.0], [1.0, itself]];
            alpha(&data.view(), Distance::CustomMatrix(matrix))
        };

        for itself in [1.0, -1.0, f64::NAN] {
            assert_eq!(run(itself), run(0.0));
        }
    }

    #[test]
    fn test_alpha_bootstrap_nominal_reference() {
        let data = array![
            [1.0, 1.0, f64::NAN, 1.0],
            [2.0, 2.0, 3.0, 2.0],
            [3.0, 3.0, 3.0, 3.0],
            [3.0, 3.0, 3.0, 3.0],
            [2.0, 2.0, 2.0, 2.0],
            [1.0, 2.0, 3.0, 4.0],
            [4.0, 4.0, 4.0, 4.0],
            [1.0, 1.0, 2.0, 1.0],
            [2.0, 2.0, 2.0, 2.0],
            [f64::NAN, 5.0, 5.0, 5.0],
            [f64::NAN, f64::NAN, 1.0, 1.0]
        ];

        let (codes, unique_values) = factorize_values(&data.view());
        let result = alpha_bootstrap_from_factorized(
            &codes.view(),
            &unique_values,
            Distance::Nominal,
            &(0..codes.nrows()).collect::<Vec<_>>(),
            resamples(codes.nrows(), 5000, Some(12345)),
        )
        .unwrap();

        assert_approx_eq!(result.alpha, 0.7434211, epsilon = 1e-6);
        assert_eq!(result.distribution.len(), 5000);
    }

    #[test]
    fn test_alpha_bootstrap_resamples_units() {
        let codes = array![[0, 0], [1, 1], [0, 1]];
        let values = [1.0, 2.0];
        let clustered = |groups: &[usize], counts: Array2<f64>| {
            alpha_bootstrap_from_factorized(
                &codes.view(),
                &values,
                Distance::Nominal,
                groups,
                counts.rows(),
            )
        };
        let run = |counts: Array2<f64>| clustered(&[0, 1, 2], counts);

        let result = run(array![[1.0, 1.0, 1.0], [3.0, 0.0, 0.0], [2.0, 1.0, 0.0]]).unwrap();
        assert_approx_eq!(result.distribution[0], result.alpha, epsilon = 1e-12);
        assert!(result.distribution[1].is_nan());
        assert_approx_eq!(result.distribution[2], 1.0, epsilon = 1e-12);

        let Interval { low, high, stderr } =
            percentile_interval(&result.distribution, 0.95).unwrap();
        assert!(result.alpha < low && low < high && high <= 1.0);
        assert_approx_eq!(
            stderr,
            (1.0 - result.alpha) / 2.0_f64.sqrt(),
            epsilon = 1e-12
        );
        assert!(percentile_interval(&[1.0, f64::NAN], 0.95).is_err());

        assert_eq!(
            run(Array2::zeros((0, 3))),
            Err(Error::Value(
                "n_resamples must be an integer of at least 2".to_owned()
            ))
        );
        assert_eq!(run(array![[1.0, 1.0]]), Err(Error::LengthMismatch));

        let pairs = clustered(&[0, 1, 0], array![[1.0, 1.0], [2.0, 0.0]]).unwrap();
        let units = run(array![[1.0, 1.0, 1.0], [2.0, 0.0, 2.0]]).unwrap();
        assert_eq!(pairs, units);
        assert_eq!(
            clustered(&[0, 1], array![[1.0, 1.0]]),
            Err(Error::LengthMismatch)
        );
        assert!(clustered(&[0, 0, 0], array![[1.0]]).is_err());
    }

    #[test]
    fn test_alpha_confidence_interval() {
        let codes = array![
            [0, 0, -1, 0],
            [1, 1, 2, 1],
            [2, 2, 2, 2],
            [0, 1, 2, 3],
            [-1, -1, 4, -1],
            [3, 3, 3, 3]
        ];
        let values = [1.0, 2.0, 3.0, 4.0, 5.0];
        let run = |clusters: &[usize], level: f64| {
            alpha_confidence_interval_from_factorized(
                &codes.view(),
                &values,
                Distance::Ordinal,
                clusters,
                level,
            )
        };

        let result = run(&[7, 1, 2, 3, 9, 5], 0.95).unwrap();
        assert_eq!(result.n_clusters, 5);
        assert!(result.low < result.alpha && result.alpha < result.high);
        assert!(-1.0 < result.low && result.high < 1.0);

        let clustered = run(&[1, 1, 2, 2, 9, 5], 0.95).unwrap();
        assert_eq!(clustered.n_clusters, 3);
        assert_approx_eq!(clustered.alpha, result.alpha, epsilon = f64::EPSILON);

        assert_eq!(run(&[0, 1], 0.95), Err(Error::LengthMismatch));
        assert!(matches!(
            run(&[0, 0, 0, 0, 1, 0], 0.95),
            Err(Error::InsufficientData(_))
        ));
        assert!(matches!(
            run(&[0, 1, 2, 3, 4, 5], 1.0),
            Err(Error::Value(_))
        ));
    }

    #[test]
    fn test_alpha_confidence_interval_without_width() {
        let run = |codes: Array2<i64>, distance: Distance| {
            let clusters: Vec<usize> = (0..codes.nrows()).collect();
            let values = [1.0, 2.0, 3.0, 4.0];
            alpha_confidence_interval_from_factorized(
                &codes.view(),
                &values,
                distance,
                &clusters,
                0.95,
            )
        };

        for codes in [array![[0, 0], [1, 1]], array![[0, 1], [1, 0]]] {
            let result = run(codes, Distance::Nominal).unwrap();
            assert!(has_no_width(result.alpha, result.stderr));
            assert_eq!(
                (result.stderr, result.low, result.high),
                (0.0, result.alpha, result.alpha)
            );
        }

        let pairs = Array2::from_shape_fn((4, 4), |(i, j)| f64::from(u8::from(i ^ j == 1)));
        assert_eq!(
            run(array![[0, 1], [2, 3]], Distance::CustomMatrix(pairs)),
            Err(Error::Value(
                "alpha has no confidence interval: alpha must be above -1 / (n - 1) for n ratings per unit".to_owned()
            ))
        );
        assert_eq!(
            run(
                array![[0, 1], [2, 3]],
                Distance::CustomMatrix(Array2::zeros((4, 3)))
            ),
            Err(Error::LengthMismatch)
        );
    }

    #[test]
    fn test_alpha_bootstrap_needs_two_units() {
        let codes = array![[0, 1], [0, -1]];

        assert_eq!(pairable_units(&codes.view()), vec![0]);
        assert_eq!(
            alpha_bootstrap_from_factorized(
                &codes.view(),
                &[1.0, 2.0],
                Distance::Nominal,
                &[0, 1],
                [array![1.0, 1.0]],
            ),
            Err(Error::InsufficientData(
                "alpha_bootstrap needs at least two units with two or more ratings, or two clusters of them".into()
            ))
        );
    }

    #[test]
    fn test_alpha_from_factorized_checks_codes() {
        let values = [1.0, 2.0];
        let run =
            |codes: Array2<i64>| alpha_from_factorized(&codes.view(), &values, Distance::Nominal);

        assert_eq!(run(array![[0, 5], [1, 0]]), Err(Error::IndexOutOfRange));
        assert_eq!(run(array![[0, -2], [1, 0]]), Err(Error::IndexOutOfRange));
        assert_eq!(
            run(array![[0, -1], [1, -1]]),
            Err(Error::InsufficientRatings)
        );
        assert_eq!(run(array![[0, 0], [0, 0]]), Err(Error::NoVariation));
        assert!(run(array![[0, 0], [1, 1]]).is_ok());
    }
}
