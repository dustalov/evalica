//! Finds the problems of the data before any method runs, as `evalica.lint` in Python.
//!
//! Every function runs the checks of the methods without fitting them and returns every problem that it finds, while
//! a method stops at the first error. Malformed input, such as columns of different lengths, still gives an error.
//!
//! ```
//! use evalica::{Comparisons, Winner, lint};
//!
//! // pizza = 0, burger = 1, sushi = 2
//! let winners = [Winner::X, Winner::X, Winner::Y, Winner::X];
//! let comparisons = Comparisons::new(&[0, 1, 1, 0], &[1, 2, 2, 0], &winners, 3);
//! let findings: Vec<String> = lint::comparisons(&comparisons, None)?
//!     .iter()
//!     .map(|finding| format!("{} {}", finding.problem.name(), finding.affects.join(" ")))
//!     .collect();
//!
//! assert_eq!(findings, [
//!     "SeparationError bradley_terry eigen newman",
//!     "SelfComparisonWarning average_win_rate bradley_terry counting eigen elo newman pagerank",
//!     "UnevenComparisonsWarning counting eigen pagerank",
//!     "SmallSampleWarning bootstrap covariance",
//!     "OneSidedPairsWarning bootstrap(average_win_rate)",
//! ]);
//! # Ok::<(), evalica::Error>(())
//! ```

use std::collections::BTreeSet;
use std::fmt;

use ndarray::ArrayView2;

use crate::alpha::{
    Distance, alpha_from_factorized, effective_clusters, n_disagreeing, pairable_units,
};
use crate::checks::{
    constant_scores, few_disagreements, few_items, few_units, one_sided, self_comparisons,
    uneven_comparisons,
};
use crate::covariance::{few_clusters, few_links};
use crate::error::Error;
use crate::method::{BradleyTerry, Comparisons, Eigen, Method, Newman, WIN_WEIGHT};
use crate::scores::{Checked, ItemScores, stderr_of};
use crate::warning::Warning;

/// The intervals of the methods that place every element relative to the others, also through those between them.
const RELATIVE: [&str; 4] = [
    "bootstrap(bradley_terry)",
    "bootstrap(newman)",
    "covariance(bradley_terry)",
    "covariance(newman)",
];

/// The methods that rank elements from comparisons.
pub const RANKINGS: [&str; 7] = [
    "average_win_rate",
    "bradley_terry",
    "counting",
    "eigen",
    "elo",
    "newman",
    "pagerank",
];

/// The methods whose scores grow with the number of comparisons.
pub const COUNTED: [&str; 3] = ["counting", "eigen", "pagerank"];

/// The functions that give Krippendorff's alpha an interval.
pub const INTERVALS: [&str; 2] = ["alpha_bootstrap", "alpha_confidence_interval"];

/// What is wrong with the data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Problem {
    /// A function gives no answer.
    Error(Error),
    /// A function gives an answer that should not be taken as it is.
    Warning(Warning),
}

impl Problem {
    /// The name of the error or the warning in every binding.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Error(error) => error.name(),
            Self::Warning(warning) => warning.name(),
        }
    }
}

impl From<Error> for Problem {
    fn from(error: Error) -> Self {
        Self::Error(error)
    }
}

impl From<Warning> for Problem {
    fn from(warning: Warning) -> Self {
        Self::Warning(warning)
    }
}

impl fmt::Display for Problem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Error(error) => error.fmt(f),
            Self::Warning(warning) => warning.fmt(f),
        }
    }
}

/// A problem of the data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Finding {
    /// The error or the warning that the functions in `affects` give.
    pub problem: Problem,
    /// The names of these functions in Python, with their default options.
    pub affects: Vec<&'static str>,
}

impl Finding {
    fn new(problem: impl Into<Problem>, affects: impl Into<Vec<&'static str>>) -> Self {
        Self {
            problem: problem.into(),
            affects: affects.into(),
        }
    }
}

impl fmt::Display for Finding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self { problem, affects } = self;
        write!(
            f,
            "{}: {problem} (affects {})",
            problem.name(),
            affects.join(", ")
        )
    }
}

/// Finds why comparisons may not support a ranking, before fitting any method.
///
/// The errors come first: the scores of some methods do not exist, or all the comparisons are one cluster.
/// The warnings follow: comparisons of an element with itself, elements with far fewer comparisons than another,
/// elements with too few effective clusters, or whose differences rest on too few, and pairs where one element won
/// every comparison. The covariance and the bootstrap also give the problems of the method that they take.
/// What only a fit shows, such as a method that does not converge, is not here.
/// The methods have their default options, so the weights of wins and ties in `comparisons` do not matter.
///
/// No finding does not mean that the data are good. No check can see that the comparisons in a cluster are related
/// when `clusters` is not given, that the prompts or the voters are not those you care about, or that the votes
/// are manipulated.
///
/// # Errors
///
/// Returns an error if the input is malformed: the lengths differ, an element is out of range, or a weight is invalid.
pub fn comparisons(
    comparisons: &Comparisons,
    clusters: Option<&[usize]>,
) -> Result<Vec<Finding>, Error> {
    let comparisons = &Comparisons {
        win_weight: WIN_WEIGHT,
        tie_weight: None,
        ..*comparisons
    };
    let n = comparisons.xs.len();
    let own: Vec<usize>;
    let groups = if let Some(clusters) = clusters {
        clusters
    } else {
        own = (0..n).collect();
        &own
    };

    Method::Counting.check_comparisons(comparisons)?;

    if groups.len() != n {
        return Err(Error::LengthMismatch);
    }

    let mut findings = undefined_scores(comparisons)?;
    let weights = comparisons.weights();
    let used: BTreeSet<usize> = (0..n)
        .filter(|&i| comparisons.xs[i] != comparisons.ys[i] && weights[i] > 0.0)
        .map(|i| groups[i])
        .collect();

    let alone = [
        (
            "bootstrap",
            groups.iter().collect::<BTreeSet<_>>().len() < 2,
        ),
        ("covariance", used.len() == 1),
    ];
    let alone: Vec<&str> = alone
        .iter()
        .filter(|(_, alone)| *alone)
        .map(|&(name, _)| name)
        .collect();

    if !alone.is_empty() {
        let error =
            Error::InsufficientData("the comparisons must come from at least two clusters".into());
        findings.push(Finding::new(error, alone));
    }

    let clustered = clusters.is_some();
    let few = few_clusters(&Method::Counting, comparisons, groups, clustered)?;
    let bradley_terry = BradleyTerry::default().into();
    let links = few_links(&bradley_terry, comparisons, groups, few.as_ref(), clustered)?;
    let one_sided = one_sided(comparisons)?;
    findings.extend(self_comparisons(comparisons).map(|warning| Finding::new(warning, RANKINGS)));
    let uneven = uneven_comparisons(&Method::Counting, comparisons)?;
    findings.extend(uneven.map(|warning| Finding::new(warning, COUNTED)));
    findings.extend(few.map(|warning| Finding::new(warning, ["bootstrap", "covariance"])));
    findings.extend(links.map(|warning| Finding::new(warning, RELATIVE)));
    findings
        .extend(one_sided.map(|warning| Finding::new(warning, ["bootstrap(average_win_rate)"])));

    Ok(findings)
}

/// Finds why the scores of some methods do not exist; the methods with the same reason share one finding.
///
/// The finding has the hint of Newman's method when that is one of them, as it helps with all three.
fn undefined_scores(comparisons: &Comparisons) -> Result<Vec<Finding>, Error> {
    let mut findings: Vec<Finding> = Vec::new();

    for method in [
        Method::from(Newman::default()),
        Eigen::default().into(),
        BradleyTerry::default().into(),
    ] {
        let error = match method.check_comparisons(comparisons) {
            Ok(()) => continue,
            Err(
                error @ (Error::Separated { .. }
                | Error::WeaklyLinked { .. }
                | Error::UndefinedTieParameter),
            ) => error,
            Err(error) => return Err(error),
        };

        let same = |finding: &&mut Finding| match (&finding.problem, &error) {
            (
                Problem::Error(Error::Separated { groups, .. }),
                Error::Separated { groups: other, .. },
            ) => groups == other,
            (Problem::Error(known), error) => known == error,
            _ => false,
        };

        if let Some(finding) = findings.iter_mut().find(same) {
            finding.affects.push(method.name());
            finding.affects.sort_unstable();
        } else {
            findings.push(Finding::new(error, [method.name()]));
        }
    }

    Ok(findings)
}

/// Finds why scores on the items of a benchmark may not support a leaderboard.
///
/// There can be too few items, or clusters of them, for a model, or all the scores are the same, so that the intervals
/// have no width. No finding does not mean that the data are good: no check can see that the items are related
/// when there are no clusters, or that they leaked into the training data.
///
/// # Errors
///
/// Returns an error if the input is malformed, as [`crate::scores::leaderboard`] does.
pub fn scores(scores: &ItemScores) -> Result<Vec<Finding>, Error> {
    let affects = ["leaderboard"];
    let checked = match Checked::new(scores) {
        Err(error @ Error::InsufficientData(_)) => return Ok(vec![Finding::new(error, affects)]),
        checked => checked?,
    };
    let (point, covariance) = checked.estimated();
    let stderr = stderr_of(&point.view(), &covariance.view());

    Ok([
        few_items(
            &checked.n_clusters,
            &checked.effective_clusters,
            scores.clusters.is_some(),
            scores.human.is_some(),
        ),
        (!checked.proportions)
            .then(|| constant_scores(&(&point - &stderr).view(), &(&point + &stderr).view()))
            .flatten(),
    ]
    .into_iter()
    .flatten()
    .map(|warning| Finding::new(warning, affects))
    .collect())
}

/// Finds why ratings may not support an interval of Krippendorff's alpha.
///
/// Alpha does not exist, or there are too few units, or clusters of them, or the raters disagree in too few.
/// No finding does not mean that the data are good: no check can see that the units are related when `clusters`
/// is not given, or that the raters did not work alone.
///
/// # Arguments
///
/// * `matrix_indices` - Coded matrix with -1 for missing values, one row per unit
/// * `unique_values` - Unique values corresponding to the codes
/// * `distance` - Distance metric that alpha will use
/// * `clusters` - The cluster of every unit; without clusters, every unit is its own
///
/// # Errors
///
/// Returns an error if a code is out of range, the ratings do not fit the distance, or the clusters do not match
/// the units.
pub fn ratings(
    matrix_indices: &ArrayView2<i64>,
    unique_values: &[f64],
    distance: &Distance,
    clusters: Option<&[usize]>,
) -> Result<Vec<Finding>, Error> {
    let n_units = matrix_indices.nrows();
    let groups: Vec<usize> = clusters.map_or_else(|| (0..n_units).collect(), <[usize]>::to_vec);

    if groups.len() != n_units {
        return Err(Error::LengthMismatch);
    }

    match alpha_from_factorized(matrix_indices, unique_values, distance.clone()) {
        Ok(_) => {}
        Err(error @ (Error::InsufficientRatings | Error::NoVariation)) => {
            return Ok(vec![Finding::new(
                error,
                [&["alpha"], &INTERVALS[..]].concat(),
            )]);
        }
        Err(error) => return Err(error),
    }

    let units: BTreeSet<usize> = pairable_units(matrix_indices)
        .into_iter()
        .map(|unit| groups[unit])
        .collect();

    if units.len() < 2 {
        let error = Error::InsufficientData(
            "an interval needs at least two units with two or more ratings, or two clusters of them".into(),
        );
        return Ok(vec![Finding::new(error, INTERVALS)]);
    }

    let effective = effective_clusters(matrix_indices, unique_values, distance.clone(), &groups)?;
    let clustered = clusters.is_some();
    let never = (n_disagreeing(matrix_indices, &groups) == 0).then(|| Warning::ZeroWidth {
        reason: "the raters never disagree",
        elements: Vec::new(),
    });

    Ok([
        few_units(units.len(), effective, clustered),
        few_disagreements(matrix_indices, &groups, clustered),
        never,
    ]
    .into_iter()
    .flatten()
    .map(|warning| Finding::new(warning, INTERVALS))
    .collect())
}

#[cfg(test)]
mod tests {
    use ndarray::{Array2, array};
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    use super::{BTreeSet, Finding, Problem, comparisons, ratings, scores as scores_findings};
    use crate::Winner;
    use crate::alpha::{Distance, alpha_confidence_interval_from_factorized};
    use crate::covariance::{covariance, few_links};
    use crate::error::Error;
    use crate::method::{BradleyTerry, Comparisons, Eigen, Elo, Method, Newman, PageRank};
    use crate::scores::ItemScores;

    fn methods() -> [Method; 7] {
        // The checks do not depend on the limit, and only they matter here.
        let limit = 10;

        [
            Method::Counting,
            Method::AverageWinRate,
            BradleyTerry {
                limit,
                ..Default::default()
            }
            .into(),
            Newman {
                limit,
                ..Default::default()
            }
            .into(),
            Eigen {
                limit,
                ..Default::default()
            }
            .into(),
            PageRank {
                limit,
                ..Default::default()
            }
            .into(),
            Elo::default().into(),
        ]
    }

    fn errors<'a>(findings: &'a [Finding], name: &str) -> Vec<&'a str> {
        findings
            .iter()
            .filter(|finding| {
                matches!(finding.problem, Problem::Error(_)) && finding.affects.contains(&name)
            })
            .map(|finding| finding.problem.name())
            .collect()
    }

    #[test]
    fn test_few_users_who_link_groups_are_found() {
        let triads = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)].repeat(40);
        let (xs, ys): (Vec<usize>, Vec<usize>) =
            triads.into_iter().chain([(2, 3)].repeat(4)).unzip();
        let rounds = [[Winner::X; 6], [Winner::Y; 6]].concat().repeat(20);
        let winners = [rounds, [Winner::X, Winner::Y].repeat(2)].concat();
        let users: Vec<usize> = (0..240).chain([240, 241].repeat(2)).collect();
        let data = Comparisons::new(&xs, &ys, &winners, 6);
        let findings = comparisons(&data, Some(&users)).unwrap();

        assert_eq!(findings.len(), 1);
        assert_eq!(
            findings[0].to_string(),
            "SmallSampleWarning: only 2 effective clusters behind some differences for [0, 1, 2, 3, 4, 5]; \
             with fewer than 30, the intervals can be too narrow (affects bootstrap(bradley_terry), bootstrap(newman), \
             covariance(bradley_terry), covariance(newman))"
        );
        assert_eq!(
            few_links(&PageRank::default().into(), &data, &users, None, true),
            Ok(None)
        );
        assert_eq!(
            few_links(&Newman::default().into(), &data, &[0], None, true),
            Err(Error::LengthMismatch)
        );
    }

    #[test]
    fn test_comparisons_find_the_errors_of_the_methods() {
        let mut rng = StdRng::seed_from_u64(0);
        let winners = [Winner::Draw, Winner::X, Winner::Y];

        for _ in 0..500 {
            let (n, total) = (rng.random_range(0..25), rng.random_range(1..6));
            let xs: Vec<usize> = (0..n).map(|_| rng.random_range(0..total)).collect();
            let ys: Vec<usize> = (0..n).map(|_| rng.random_range(0..total)).collect();
            let won: Vec<Winner> = (0..n).map(|_| winners[rng.random_range(0..3)]).collect();
            let weights: Vec<f64> = (0..n)
                .map(|_| [0.0, 1e-9, 1.0, 3.0][rng.random_range(0..4)])
                .collect();
            let groups: Vec<usize> = (0..n).map(|_| rng.random_range(0..3)).collect();
            let data = Comparisons {
                weights: Some((&weights).into()),
                ..Comparisons::new(&xs, &ys, &won, total)
            };
            let findings = comparisons(&data, Some(&groups)).unwrap();

            for method in methods() {
                let expected = errors(&findings, method.name());

                match method.fit(&data) {
                    Ok(_) => assert!(expected.is_empty(), "{method:?} {findings:?}"),
                    Err(error) => assert_eq!(expected, [error.name()]),
                }

                if expected.is_empty() && !matches!(method, Method::AverageWinRate | Method::Elo(_))
                {
                    let insufficient = matches!(
                        covariance(&method, &data, &groups),
                        Err(Error::InsufficientData(_))
                    );
                    assert_eq!(!errors(&findings, "covariance").is_empty(), insufficient);
                }
            }
        }
    }

    #[test]
    fn test_ratings_find_the_errors_of_alpha() {
        let mut rng = StdRng::seed_from_u64(0);
        let values = [1.0, 2.0];

        for _ in 0..500 {
            let codes = Array2::from_shape_simple_fn((rng.random_range(1..5), 2), || {
                rng.random_range(-1_i64..2)
            });
            let clusters: Vec<usize> = codes
                .rows()
                .into_iter()
                .map(|_| rng.random_range(0..3))
                .collect();
            let findings =
                ratings(&codes.view(), &values, &Distance::Nominal, Some(&clusters)).unwrap();
            let expected = errors(&findings, "alpha_confidence_interval");
            let result = alpha_confidence_interval_from_factorized(
                &codes.view(),
                &values,
                Distance::Nominal,
                &clusters,
                0.95,
            );
            assert_eq!(
                expected,
                result.err().iter().map(Error::name).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn test_findings_are_those_of_python() {
        let winners = [Winner::X; 4];
        let data = Comparisons::new(&[0, 1, 2, 2], &[1, 2, 2, 1], &winners, 3);
        let findings: Vec<String> = comparisons(&data, None)
            .unwrap()
            .iter()
            .map(Finding::to_string)
            .collect();

        let weighted = Comparisons {
            win_weight: 0.0,
            tie_weight: Some(0.0),
            ..data
        };
        assert_eq!(comparisons(&weighted, None), comparisons(&data, None));

        assert_eq!(
            findings,
            [
                "SeparationError: the scores do not exist because each group never lost to a later one: [0] > [1, 2]; \
                 use bradley_terry with smoothing > 0 (affects bradley_terry, eigen, newman)",
                "SelfComparisonWarning: 1 of 4 comparisons are of an element with itself and are left out \
                 (affects average_win_rate, bradley_terry, counting, eigen, elo, newman, pagerank)",
                "UnevenComparisonsWarning: compared less than half as often as 1: [0]; the scores grow with the number of \
                 comparisons, so consider bradley_terry (affects counting, eigen, pagerank)",
                "SmallSampleWarning: only 1 comparisons for [0, 1, 2]; with fewer than 30, the intervals can be too narrow \
                 (affects bootstrap, covariance)",
                "OneSidedPairsWarning: a win rate of 0 or 1, as in 1 of the pairs, seems to have no variance, so the \
                 intervals can be far too narrow; consider bradley_terry (affects bootstrap(average_win_rate))",
            ]
        );

        let agreed = array![[0, 0], [1, 1], [1, 1]];
        let names: BTreeSet<&str> = ratings(&agreed.view(), &[1.0, 2.0], &Distance::Nominal, None)
            .unwrap()
            .iter()
            .map(|finding| finding.problem.name())
            .collect();
        assert_eq!(names, ["SmallSampleWarning", "ZeroWidthWarning"].into());
    }

    #[test]
    fn test_malformed_input_is_an_error() {
        let winners = [Winner::X; 2];
        let data = Comparisons::new(&[0, 1], &[1, 0], &winners, 2);
        assert_eq!(comparisons(&data, Some(&[0])), Err(Error::LengthMismatch));
        assert_eq!(
            comparisons(
                &Comparisons {
                    weights: Some((&[1.0, -1.0]).into()),
                    ..data
                },
                None
            ),
            Err(Error::InvalidWeight)
        );

        let codes = array![[0, 1], [1, 1]];
        assert_eq!(
            ratings(&codes.view(), &[1.0], &Distance::Nominal, None),
            Err(Error::IndexOutOfRange)
        );
        assert_eq!(
            ratings(&codes.view(), &[1.0, 2.0], &Distance::Nominal, Some(&[0])),
            Err(Error::LengthMismatch)
        );
    }

    #[test]
    fn test_scores_find_the_warnings_of_a_leaderboard() {
        let table = Array2::from_shape_fn((2, 40), |(model, item)| {
            f64::from(u8::from(model == 0 || item % 2 == 0))
        });
        let findings = |scores: &ItemScores| -> Vec<String> {
            let findings = scores_findings(scores).unwrap();
            assert!(
                findings
                    .iter()
                    .all(|finding| finding.affects == ["leaderboard"])
            );
            findings
                .iter()
                .map(|finding| finding.problem.to_string())
                .collect()
        };

        let few = "only 40 items for [0, 1]; with fewer than 300, the intervals can be too narrow";

        assert_eq!(findings(&ItemScores::new(&table)), [few]);
        assert_eq!(findings(&ItemScores::new(&Array2::ones((2, 40)))), [few]);
        assert_eq!(
            findings(&ItemScores::new(&(Array2::ones((2, 40)) * 0.5))),
            [
                few,
                "the intervals of [0, 1] have no width, which does not mean that their scores are certain: \
                 the scores do not vary",
            ]
        );
        assert_eq!(
            findings(&ItemScores::new(&Array2::ones((2, 1)))),
            ["scores need at least two items, or two clusters"]
        );
        assert!(scores_findings(&ItemScores::new(&(table * f64::INFINITY))).is_err());
    }
}
