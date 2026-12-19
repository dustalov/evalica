use ndarray::ArrayView1;

/// Implements Krippendorff's alpha for inter-rater reliability.
pub mod alpha;
/// Implements the Bradley–Terry model and related methods.
pub mod bradley_terry;
/// Implements counting-based rating methods.
pub mod counting;
/// Implements the Elo rating system.
pub mod elo;
/// Defines the errors of every binding.
pub mod error;
/// Implements linear algebra-based rating methods.
pub mod linalg;
#[cfg(feature = "python")]
mod python;
/// Checks the comparisons once for every binding.
pub mod support;
/// Contains utility functions and macros.
pub mod utils;
#[cfg(feature = "wasm")]
pub mod wasm;

/// How an iterative solver stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Convergence {
    /// The number of iterations performed.
    pub iterations: usize,
    /// Whether the change in the last iteration was below the tolerance.
    pub converged: bool,
}

/// The outcome of the pairwise comparison.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Winner {
    /// There is a tie.
    Draw = 0,
    /// The first element won.
    X = 1,
    /// The second element won.
    Y = 2,
}

impl TryFrom<u8> for Winner {
    type Error = error::Error;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Draw),
            1 => Ok(Self::X),
            2 => Ok(Self::Y),
            _ => Err(error::Error::UnknownWinner),
        }
    }
}

impl Winner {
    /// Reinterprets the winner codes as winners without copying.
    ///
    /// # Errors
    ///
    /// Returns an error if any code is not a valid winner.
    pub fn view_from<'a>(codes: &ArrayView1<'a, u8>) -> Result<ArrayView1<'a, Self>, error::Error> {
        if codes.iter().any(|&code| Self::try_from(code).is_err()) {
            return Err(error::Error::UnknownWinner);
        }

        // SAFETY: Winner is repr(u8) and every code is a valid discriminant.
        Ok(unsafe { codes.raw_view().cast::<Self>().deref_into_view() })
    }
}

impl From<Winner> for u8 {
    fn from(val: Winner) -> Self {
        match val {
            Winner::Draw => 0,
            Winner::X => 1,
            Winner::Y => 2,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Winner;
    use ndarray::{array, s};

    #[test]
    fn test_view_from() {
        let codes = array![1u8, 0, 2, 7, 2];

        let winners = Winner::view_from(&codes.slice(s![..3])).unwrap();
        assert_eq!(winners, array![Winner::X, Winner::Draw, Winner::Y]);

        let strided = Winner::view_from(&codes.slice(s![..;2])).unwrap();
        assert_eq!(strided, array![Winner::X, Winner::Y, Winner::Y]);

        let invalid = Winner::view_from(&codes.slice(s![1..;2])).unwrap_err();
        assert_eq!(invalid, crate::error::Error::UnknownWinner);
    }
}
