//! Tests whether a judge, such as an LLM, can replace the human annotators.

use std::str::FromStr;

use ndarray::{ArrayView1, ArrayView2};

use crate::checks::FEW_DISAGREEMENTS;
use crate::error::Error;
use crate::utils::student_cdf;
use crate::warning::Warning;

/// The largest absolute value of a label whose squared differences cannot overflow when summed.
const LABEL_LIMIT: f64 = 1e150;

/// How a label is compared with those of the remaining humans.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Scoring {
    /// The share of equal labels.
    #[default]
    Accuracy,
    /// The negative root mean squared difference, for numbers.
    NegRmse,
}

impl FromStr for Scoring {
    type Err = Error;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        match name {
            "accuracy" => Ok(Self::Accuracy),
            "neg_rmse" => Ok(Self::NegRmse),
            _ => Err(Error::Value(
                "scoring must be 'accuracy' or 'neg_rmse'".to_owned(),
            )),
        }
    }
}

/// The options of [`judge_check`] with the defaults of Python.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JudgeOptions {
    /// How a label is compared with those of the remaining humans.
    pub scoring: Scoring,
    /// The allowed advantage of the humans, at least 0 and below 1: 0.2 for experts and 0.1 for crowd workers.
    pub epsilon: f64,
    /// The false discovery rate, between 0 and 1.
    pub q: f64,
    /// The annotators with fewer items are skipped.
    pub min_items: usize,
}

impl Default for JudgeOptions {
    fn default() -> Self {
        Self {
            scoring: Scoring::Accuracy,
            epsilon: 0.2,
            q: 0.05,
            min_items: 30,
        }
    }
}

impl JudgeOptions {
    fn check(&self) -> Result<(), Error> {
        let message = if !(0.0..1.0).contains(&self.epsilon) {
            "epsilon must be at least 0 and below 1"
        } else if !(self.q > 0.0 && self.q < 1.0) {
            "q must be between 0 and 1"
        } else if self.min_items < 2 {
            "min_items must be an integer of at least 2"
        } else {
            return Ok(());
        };

        Err(Error::Value(message.to_owned()))
    }
}

/// The test of the judge against one annotator.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnnotatorTest {
    /// The row of the annotator.
    pub annotator: usize,
    /// The items that the annotator labelled together with the judge and another annotator.
    pub items: usize,
    /// The share of the items where the judge matches the other humans at least as well as the annotator does.
    pub judge_advantage: f64,
    /// The share of the items where the annotator matches the other humans at least as well as the judge does.
    pub human_advantage: f64,
    /// The p-value before the correction for the number of the annotators.
    pub p_value: f64,
    /// Whether the judge can replace the annotator.
    pub replaced: bool,
}

/// The result of the alternative annotator test.
#[derive(Clone, Debug, PartialEq)]
pub struct JudgeCheck {
    /// Whether the judge can replace the humans: the winning rate is at least 0.5.
    pub passed: bool,
    /// The share of the tested annotators that the judge can replace.
    pub winning_rate: f64,
    /// How often the judge agrees with the other humans at least as well as an annotator, averaged.
    pub advantage: f64,
    /// The tested annotators.
    pub annotators: Vec<AnnotatorTest>,
    /// The rows of the annotators with fewer than `min_items` items, who are not tested.
    pub skipped: Vec<usize>,
}

/// Checks whether the judge can replace the human annotators, as `evalica.judge_check` in Python.
///
/// The `humans` have one row per annotator and one column per item, and the `judge` one label per item; NaN is a
/// missing label. For [`Scoring::Accuracy`], number the labels first. Each annotator is left out in turn, and the judge
/// replaces them when it matches the remaining humans at least as often, up to `epsilon`, by a one-sided t-test.
/// [`few_disagreements`] tells when this test can be too certain.
///
/// Calderon, N., Reichart, R., Dror, R.: The Alternative Annotator Test for LLM-as-a-Judge: How to Statistically
/// Justify Replacing Human Annotators with LLMs. In: Proceedings of the 63rd Annual Meeting of the Association
/// for Computational Linguistics, pp. 16051--16081 (2025). <https://doi.org/10.18653/v1/2025.acl-long.782>
///
/// # Errors
///
/// Returns an error if an option is invalid, the shapes do not match, a label is too large for [`Scoring::NegRmse`],
/// or no annotator has enough items.
pub fn judge_check(
    judge: &ArrayView1<f64>,
    humans: &ArrayView2<f64>,
    options: &JudgeOptions,
) -> Result<JudgeCheck, Error> {
    options.check()?;

    if judge.len() != humans.ncols() {
        return Err(Error::LengthMismatch);
    }

    let labels = |item: usize| {
        humans
            .column(item)
            .into_iter()
            .filter(|label| !label.is_nan())
    };
    let items: Vec<usize> = (0..judge.len())
        .filter(|&item| !judge[item].is_nan() && labels(item).count() >= 2)
        .collect();

    if options.scoring == Scoring::NegRmse
        && items.iter().any(|&item| {
            judge[item].abs() > LABEL_LIMIT || labels(item).any(|label| label.abs() > LABEL_LIMIT)
        })
    {
        return Err(Error::Value(
            "neg_rmse needs labels between -1e150 and 1e150".to_owned(),
        ));
    }

    let (mut annotators, mut skipped) = (Vec::new(), Vec::new());

    for annotator in 0..humans.nrows() {
        let rated = items
            .iter()
            .filter(|&&item| !humans[[annotator, item]].is_nan());
        let n = rated.clone().count();

        if n < options.min_items {
            skipped.push(annotator);
            continue;
        }

        let (mut judge_wins, mut human_wins) = (0, 0);

        for &item in rated {
            let score = |label| score(label, &humans.column(item), annotator, options.scoring);
            let (human, machine) = (score(humans[[annotator, item]]), score(judge[item]));
            judge_wins += usize::from(machine >= human);
            human_wins += usize::from(human >= machine);
        }

        annotators.push(AnnotatorTest {
            annotator,
            items: n,
            judge_advantage: judge_wins as f64 / n as f64,
            human_advantage: human_wins as f64 / n as f64,
            p_value: p_value(n, judge_wins, human_wins, options.epsilon),
            replaced: false,
        });
    }

    if annotators.is_empty() {
        return Err(Error::InsufficientData(
            format!(
                "no annotator has {} items with a judge label and another human label; \
                 give humans one row per annotator, or lower min_items",
                options.min_items
            )
            .into(),
        ));
    }

    let p_values: Vec<f64> = annotators.iter().map(|test| test.p_value).collect();

    for (test, adjusted) in annotators.iter_mut().zip(benjamini_yekutieli(&p_values)) {
        test.replaced = adjusted <= options.q;
    }

    let tested = annotators.len() as f64;
    let winning_rate = annotators.iter().filter(|test| test.replaced).count() as f64 / tested;
    let advantages = annotators.iter().map(|test| test.judge_advantage);

    Ok(JudgeCheck {
        passed: winning_rate >= 0.5,
        winning_rate,
        advantage: advantages.sum::<f64>() / tested,
        annotators,
        skipped,
    })
}

/// How well the label matches those of the humans but the left-out one, who has at least one other label to match.
#[expect(clippy::float_cmp)]
fn score(label: f64, labels: &ArrayView1<f64>, left_out: usize, scoring: Scoring) -> f64 {
    let (mut sum, mut count) = (0.0, 0);

    for (annotator, &other) in labels.iter().enumerate() {
        if annotator == left_out || other.is_nan() {
            continue;
        }

        count += 1;
        sum += match scoring {
            Scoring::Accuracy => f64::from(u8::from(other == label)),
            Scoring::NegRmse => (other - label) * (other - label),
        };
    }

    match scoring {
        Scoring::Accuracy => sum / f64::from(count),
        Scoring::NegRmse => -(sum / f64::from(count)).sqrt(),
    }
}

/// Warns when the judge replaces an annotator, but one of the two does better on fewer than [`FEW_DISAGREEMENTS`] items.
#[must_use]
#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn few_disagreements(annotators: &[AnnotatorTest]) -> Option<Warning> {
    annotators
        .iter()
        .filter(|test| test.replaced)
        .map(|test| {
            (test.items as f64 * (2.0 - test.judge_advantage - test.human_advantage)).round()
                as usize
        })
        .min()
        .filter(|&count| count < FEW_DISAGREEMENTS)
        .map(|count| Warning::FewDisagreements {
            count,
            threshold: FEW_DISAGREEMENTS,
            unit: "items",
        })
}

/// One-sided paired t-test that the mean advantage of the human over the judge is below epsilon.
fn p_value(n: usize, judge_wins: usize, human_wins: usize, epsilon: f64) -> f64 {
    // Calderon et al. (2025), Section 3: a paired t-test, whose statistic is infinite when the differences do not vary.
    let total = n as f64;
    let sum = human_wins as f64 - judge_wins as f64;
    let disagreements = (2 * n - judge_wins - human_wins) as f64;
    let mean = sum / total;
    let variance = (disagreements - sum * mean) / (total - 1.0);

    if variance <= 0.0 {
        return f64::from(u8::from(mean >= epsilon));
    }

    student_cdf(n - 1, (mean - epsilon) / (variance / total).sqrt())
}

/// Adjusts the p-values for the false discovery rate under any dependence, as `scipy.stats` does.
fn benjamini_yekutieli(p_values: &[f64]) -> Vec<f64> {
    let m = p_values.len();
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| p_values[a].total_cmp(&p_values[b]));

    // Benjamini and Yekutieli (2001), Theorem 1.3: the step-up procedure at the rate q / (1 + 1/2 + ... + 1/m).
    let harmonic: f64 = (1..=m).map(|rank| 1.0 / rank as f64).sum();
    let mut adjusted = vec![0.0; m];
    let mut smallest = 1.0_f64;

    for (position, &i) in order.iter().enumerate().rev() {
        smallest = smallest.min(p_values[i] * m as f64 / (position + 1) as f64 * harmonic);
        adjusted[i] = smallest;
    }

    adjusted
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use ndarray::{Array1, Array2, array};

    fn value(message: &str) -> Error {
        Error::Value(message.to_owned())
    }

    #[test]
    fn test_neg_rmse() {
        // evalica.judge_check with solver="naive"
        let humans = array![
            [1.0, 0.0, 0.0, 0.0, 0.0, f64::NAN],
            [0.0, 0.0, 0.0, 0.0, 0.0, f64::NAN],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [f64::NAN, f64::NAN, f64::NAN, f64::NAN, 0.0, f64::NAN]
        ];
        let judge = array![0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        let options = JudgeOptions {
            scoring: "neg_rmse".parse().unwrap(),
            min_items: 5,
            ..Default::default()
        };
        let result = judge_check(&judge.view(), &humans.view(), &options).unwrap();

        assert_eq!(result.skipped, [3]);
        assert_eq!(
            result
                .annotators
                .iter()
                .map(|test| (
                    test.annotator,
                    test.items,
                    test.judge_advantage,
                    test.human_advantage
                ))
                .collect::<Vec<_>>(),
            [(0, 5, 0.8, 0.8), (1, 5, 0.8, 1.0), (2, 5, 0.8, 1.0)]
        );
        let expected = [0.2807190221252628, 0.5, 0.5];
        for (test, expected) in result.annotators.iter().zip(expected) {
            assert_relative_eq!(test.p_value, expected, max_relative = 1e-12);
            assert!(!test.replaced);
        }
        assert!(!result.passed);
        assert_eq!(result.winning_rate, 0.0);
        assert_relative_eq!(result.advantage, 0.8, max_relative = 1e-12);
    }

    #[test]
    fn test_accuracy() {
        let truth = Array1::from_shape_fn(30, |item| (item % 2) as f64);
        let humans = Array2::from_shape_fn((3, 30), |(_, item)| truth[item]);
        let options = JudgeOptions {
            epsilon: 0.1,
            ..Default::default()
        };

        let same = judge_check(&truth.view(), &humans.view(), &options).unwrap();
        assert!(same.passed);
        assert_eq!(same.winning_rate, 1.0);
        assert_eq!(same.advantage, 1.0);
        assert_eq!(
            few_disagreements(&same.annotators),
            Some(Warning::FewDisagreements {
                count: 0,
                threshold: FEW_DISAGREEMENTS,
                unit: "items"
            })
        );

        let opposite = truth.mapv(|label| 1.0 - label);
        let opposite = judge_check(&opposite.view(), &humans.view(), &options).unwrap();
        assert!(!opposite.passed);
        assert_eq!(opposite.advantage, 0.0);
        assert_eq!(few_disagreements(&opposite.annotators), None);

        let strict = JudgeOptions {
            epsilon: 0.0,
            ..options
        };
        let strict = judge_check(&truth.view(), &humans.view(), &strict).unwrap();
        assert_eq!(strict.annotators[0].p_value, 1.0);
    }

    #[test]
    fn test_benjamini_yekutieli() {
        // scipy.stats.false_discovery_control([0.6, 0.001, 0.017, 0.014], method="by")
        let adjusted = benjamini_yekutieli(&[0.6, 0.001, 0.017, 0.014]);
        for (actual, expected) in adjusted.iter().zip([
            1.0,
            0.008333333333333331,
            0.04722222222222222,
            0.04722222222222222,
        ]) {
            assert_relative_eq!(*actual, expected, max_relative = 1e-12);
        }
    }

    #[test]
    fn test_checks() {
        let judge = array![1.0, 0.0, 1.0];
        let humans = array![[1.0, 0.0, 1.0], [1.0, 0.0, 0.0]];
        let options = JudgeOptions {
            min_items: 3,
            ..Default::default()
        };
        let error = |options| judge_check(&judge.view(), &humans.view(), &options).unwrap_err();

        assert_eq!(
            "f1".parse::<Scoring>().unwrap_err(),
            value("scoring must be 'accuracy' or 'neg_rmse'")
        );

        for epsilon in [-0.1, 1.0, f64::NAN] {
            assert_eq!(
                error(JudgeOptions { epsilon, ..options }),
                value("epsilon must be at least 0 and below 1")
            );
        }

        for q in [0.0, 1.0, f64::NAN] {
            assert_eq!(
                error(JudgeOptions { q, ..options }),
                value("q must be between 0 and 1")
            );
        }

        assert_eq!(
            error(JudgeOptions {
                min_items: 1,
                ..options
            }),
            value("min_items must be an integer of at least 2")
        );
        assert_eq!(
            error(JudgeOptions {
                min_items: 4,
                ..options
            }),
            Error::InsufficientData(
                "no annotator has 4 items with a judge label and another human label; \
                 give humans one row per annotator, or lower min_items"
                    .into()
            )
        );

        let short = array![1.0];
        assert_eq!(
            judge_check(&short.view(), &humans.view(), &options).unwrap_err(),
            Error::LengthMismatch
        );

        let huge = array![1.0, f64::INFINITY, 1.0];
        let numbers = JudgeOptions {
            scoring: Scoring::NegRmse,
            ..options
        };
        assert_eq!(
            judge_check(&huge.view(), &humans.view(), &numbers).unwrap_err(),
            value("neg_rmse needs labels between -1e150 and 1e150")
        );
        assert!(judge_check(&huge.view(), &humans.view(), &options).is_ok());
    }
}
