use ndarray::ArrayView1;
use num_traits::Float;

use crate::error::Error;
use crate::method::Comparisons;
use crate::warning::Warning;

/// With fewer effective clusters, the intervals can be too narrow (Cameron and Miller, 2015, Section VI).
///
/// They give no exact limit: few means fewer than 20 to 50 clusters, and 30 lies in this range.
/// Without clusters, every comparison is its own.
pub const FEW_CLUSTERS: usize = 30;

/// Disagreeing units below which the interval of alpha is unreliable; textbooks ask for ten cases before
/// they take a proportion as normal (Brown et al., 2001, <https://doi.org/10.1214/ss/1009213286>).
pub const FEW_DISAGREEMENTS: usize = 10;

/// With fewer draws, the intervals can be too narrow.
///
/// A standard error very seldom needs more than 200 draws (Efron and Tibshirani, 1993, p. 52). A percentile
/// interval from B perfect draws covers (B - 1) / (B + 1) of its level on average, so with ten draws beyond
/// the level, it misses at most a fifth more often than it should.
#[must_use]
#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn few_draws(confidence_level: f64) -> usize {
    let beyond = (10.0 / (1.0 - confidence_level) * 1e6).round() / 1e6;
    (beyond.ceil() as usize).max(200)
}

/// Warns when elements are compared with themselves, which every method leaves out.
#[must_use]
pub fn self_comparisons(comparisons: &Comparisons) -> Option<Warning> {
    let weights = comparisons.weights();
    let counted = || {
        comparisons
            .xs
            .iter()
            .zip(&comparisons.ys)
            .zip(&weights)
            .filter(|&(_, &weight)| weight > 0.0)
    };
    let count = counted().filter(|&((x, y), _)| x == y).count();

    (count > 0).then(|| Warning::SelfComparison {
        count,
        total: counted().count(),
    })
}

/// Checks that all the inputs have the same length.
pub(crate) fn check_lengths<const N: usize>(lengths: [usize; N]) -> Result<(), Error> {
    if lengths.iter().all(|&length| length == lengths[0]) {
        Ok(())
    } else {
        Err(Error::LengthMismatch)
    }
}

/// Checks that every element is below their total number.
pub(crate) fn check_elements(elements: &ArrayView1<usize>, total: usize) -> Result<(), Error> {
    if elements.iter().all(|&element| element < total) {
        Ok(())
    } else {
        Err(Error::IndexOutOfRange)
    }
}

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

/// Checks that the confidence level is strictly between 0 and 1.
///
/// # Errors
///
/// Returns an error if the confidence level is outside (0, 1) or not a number.
pub fn check_confidence_level(confidence_level: f64) -> Result<(), Error> {
    if confidence_level > 0.0 && confidence_level < 1.0 {
        Ok(())
    } else {
        Err(Error::Value(
            "confidence_level must be between 0 and 1".to_owned(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use crate::Winner;
    use crate::method::Comparisons;
    use crate::warning::Warning;

    use super::self_comparisons;

    #[test]
    fn test_self_comparisons() {
        let (xs, ys) = ([0, 1, 0, 1, 1], [1, 0, 0, 1, 1]);
        let comparisons = Comparisons {
            weights: Some((&[1.0, 1.0, 2.0, 1.0, 0.0]).into()),
            ..Comparisons::new(&xs, &ys, &[Winner::X; 5], 2)
        };

        assert_eq!(
            self_comparisons(&comparisons),
            Some(Warning::SelfComparison { count: 2, total: 4 })
        );
        assert_eq!(
            self_comparisons(&Comparisons::new(&xs[..2], &ys[..2], &[Winner::X; 2], 2)),
            None
        );
    }
}
