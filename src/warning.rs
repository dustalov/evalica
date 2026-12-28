use std::fmt;

/// Every warning of Evalica. Each variant has the same class name in every binding.
///
/// A binding warns in the way of its language: Python with a warning of this class, JavaScript with `console.warn`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Warning {
    /// There are too few independent items, units, or clusters for reliable intervals.
    SmallSample {
        /// How many there are; for several elements, the smallest number.
        count: usize,
        /// How many there should be at least.
        threshold: usize,
        /// What is counted, such as clusters.
        unit: &'static str,
        /// The elements that have too few, or none when all the data are counted together.
        elements: Vec<usize>,
    },
    /// The raters disagree in too few units for a reliable interval of alpha, or on too few items to test a judge.
    FewDisagreements {
        /// The number of units, of clusters, or of items, where the raters disagree.
        count: usize,
        /// How many there should be at least.
        threshold: usize,
        /// What is counted: units, clusters, or items.
        unit: &'static str,
    },
    /// One element won every comparison of a pair, which no resample of the bootstrap changes.
    OneSidedPairs {
        /// The pairs, each with the winner first.
        pairs: Vec<(usize, usize)>,
    },
    /// The bootstrap draws of some elements are skewed, so that a t-test can miss differences or find false ones.
    SkewedDraws {
        /// The elements with skewed draws.
        elements: Vec<usize>,
    },
    /// Some elements were compared much less often than another, and the scores grow with the number of comparisons.
    UnevenComparisons {
        /// The element with the most comparisons, counted by their weights.
        most: usize,
        /// The elements with less than half as many.
        elements: Vec<usize>,
    },
    /// Some comparisons are of an element with itself, which says nothing about its rank, so they are left out.
    SelfComparison {
        /// The number of such comparisons with a positive weight.
        count: usize,
        /// The number of all the comparisons with a positive weight.
        total: usize,
    },
    /// The data do not vary, so the interval has no width, which does not mean certainty.
    ZeroWidth {
        /// Why the interval has no width.
        reason: &'static str,
        /// The elements whose intervals have no width, or none for alpha.
        elements: Vec<usize>,
    },
    /// There are too few bootstrap draws for reliable intervals.
    FewDraws {
        /// The number of draws of the element with the fewest.
        count: usize,
        /// How many there should be at least.
        threshold: usize,
        /// The elements with too few draws.
        elements: Vec<usize>,
    },
    /// Some resamples of the bootstrap have no estimate and are left out.
    UndefinedResamples {
        /// The number of such resamples.
        count: usize,
        /// The number of all the resamples.
        total: usize,
        /// What they do not have: scores or an alpha.
        estimate: &'static str,
    },
    /// An iterative method stopped at its iteration limit before converging.
    Convergence {
        /// The method name.
        method: &'static str,
        /// The maximum number of iterations.
        limit: usize,
    },
}

/// How many elements a warning names in its message.
const LISTED: usize = 10;

/// The first elements, and how many more there are.
pub(crate) fn listing<T: fmt::Debug>(elements: &[T]) -> String {
    match elements.get(LISTED..) {
        Some(rest) if !rest.is_empty() => {
            format!("{:?} and {} more", &elements[..LISTED], rest.len())
        }
        _ => format!("{elements:?}"),
    }
}

impl Warning {
    /// The name of the warning in every binding.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::SmallSample { .. } => "SmallSampleWarning",
            Self::FewDisagreements { .. } => "FewDisagreementsWarning",
            Self::OneSidedPairs { .. } => "OneSidedPairsWarning",
            Self::SkewedDraws { .. } => "SkewedDrawsWarning",
            Self::UnevenComparisons { .. } => "UnevenComparisonsWarning",
            Self::SelfComparison { .. } => "SelfComparisonWarning",
            Self::ZeroWidth { .. } => "ZeroWidthWarning",
            Self::FewDraws { .. } => "FewDrawsWarning",
            Self::UndefinedResamples { .. } => "UndefinedResamplesWarning",
            Self::Convergence { .. } => "ConvergenceWarning",
        }
    }
}

impl fmt::Display for Warning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SmallSample {
                count,
                threshold,
                unit,
                elements,
            } => {
                write!(f, "only {count} {unit}")?;

                if !elements.is_empty() {
                    write!(f, " for {}", listing(elements))?;
                }

                write!(
                    f,
                    "; with fewer than {threshold}, the intervals can be too narrow"
                )
            }
            Self::FewDisagreements {
                count,
                threshold,
                unit,
            } => write!(
                f,
                "the raters disagree in only {count} {unit}; with fewer than {threshold}, \
                 the result can look more certain than it is"
            ),
            Self::OneSidedPairs { pairs } => write!(
                f,
                "a win rate of 0 or 1, as in {} of the pairs, seems to have no variance, so the intervals can be \
                 far too narrow; consider bradley_terry",
                pairs.len()
            ),
            Self::SkewedDraws { elements } => write!(
                f,
                "the draws of {} are skewed, so the t-tests of the ranks can be wrong; \
                 use a scale where they are about symmetric, such as logarithms",
                listing(elements)
            ),
            Self::UnevenComparisons { most, elements } => write!(
                f,
                "compared less than half as often as {most}: {}; the scores grow with the number of comparisons, \
                 so consider bradley_terry",
                listing(elements)
            ),
            Self::SelfComparison { count, total } => write!(
                f,
                "{count} of {total} comparisons are of an element with itself and are left out"
            ),
            Self::ZeroWidth { reason, elements } if elements.is_empty() => write!(
                f,
                "the interval has no width, which does not mean that alpha is certain: {reason}"
            ),
            Self::ZeroWidth { reason, elements } => write!(
                f,
                "the intervals of {} have no width, which does not mean that their scores are certain: {reason}",
                listing(elements)
            ),
            Self::FewDraws {
                count,
                threshold,
                elements,
            } => write!(
                f,
                "only {count} draws for {}; with fewer than {threshold}, the intervals can be too narrow",
                listing(elements)
            ),
            Self::UndefinedResamples {
                count,
                total,
                estimate,
            } => write!(
                f,
                "{count} of {total} resamples have no {estimate} and are left out, which can narrow the intervals"
            ),
            Self::Convergence { method, limit } => write!(
                f,
                "{method} did not converge in {limit} iterations; increase limit"
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Warning;

    #[test]
    fn test_messages_are_those_of_python() {
        let sample = |elements| Warning::SmallSample {
            count: 5,
            threshold: 30,
            unit: "clusters",
            elements,
        };
        let constant = |elements| Warning::ZeroWidth {
            reason: "the scores do not vary",
            elements,
        };

        for (warning, expected) in [
            (
                sample(vec![]),
                "SmallSampleWarning: only 5 clusters; with fewer than 30, the intervals can be too narrow",
            ),
            (
                sample(vec![0, 2]),
                "SmallSampleWarning: only 5 clusters for [0, 2]; with fewer than 30, the intervals can be too narrow",
            ),
            (
                sample((0..12).collect()),
                "SmallSampleWarning: only 5 clusters for [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] and 2 more; with fewer than 30, the intervals can be too narrow",
            ),
            (
                Warning::SkewedDraws {
                    elements: vec![0, 2],
                },
                "SkewedDrawsWarning: the draws of [0, 2] are skewed, so the t-tests of the ranks can be wrong; use a scale where they are about symmetric, such as logarithms",
            ),
            (
                Warning::UnevenComparisons {
                    most: 1,
                    elements: vec![0, 2],
                },
                "UnevenComparisonsWarning: compared less than half as often as 1: [0, 2]; the scores grow with the number of comparisons, so consider bradley_terry",
            ),
            (
                Warning::SelfComparison { count: 2, total: 5 },
                "SelfComparisonWarning: 2 of 5 comparisons are of an element with itself and are left out",
            ),
            (
                Warning::FewDisagreements {
                    count: 3,
                    threshold: 10,
                    unit: "units",
                },
                "FewDisagreementsWarning: the raters disagree in only 3 units; with fewer than 10, the result can look more certain than it is",
            ),
            (
                Warning::OneSidedPairs {
                    pairs: vec![(0, 1)],
                },
                "OneSidedPairsWarning: a win rate of 0 or 1, as in 1 of the pairs, seems to have no variance, so the intervals can be far too narrow; consider bradley_terry",
            ),
            (
                constant(vec![]),
                "ZeroWidthWarning: the interval has no width, which does not mean that alpha is certain: the scores do not vary",
            ),
            (
                constant(vec![1]),
                "ZeroWidthWarning: the intervals of [1] have no width, which does not mean that their scores are certain: the scores do not vary",
            ),
            (
                Warning::FewDraws {
                    count: 50,
                    threshold: 200,
                    elements: vec![1],
                },
                "FewDrawsWarning: only 50 draws for [1]; with fewer than 200, the intervals can be too narrow",
            ),
            (
                Warning::UndefinedResamples {
                    count: 3,
                    total: 100,
                    estimate: "scores",
                },
                "UndefinedResamplesWarning: 3 of 100 resamples have no scores and are left out, which can narrow the intervals",
            ),
            (
                Warning::Convergence {
                    method: "newman",
                    limit: 100,
                },
                "ConvergenceWarning: newman did not converge in 100 iterations; increase limit",
            ),
        ] {
            assert_eq!(format!("{}: {warning}", warning.name()), expected);
        }
    }
}
