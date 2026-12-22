//! What the core refuses.

use std::fmt;

/// An input the core does not take. The names are those of the Python arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// A coordinate that is not finite or lies beyond [`crate::noise::MAX_COORDINATE_M`].
    Point,
    /// A number that may not be NaN, or must be finite, is not.
    Number(&'static str),
    /// An array of the wrong length.
    Length(&'static str),
}

impl Error {
    /// The argument that was wrong.
    pub fn parameter(&self) -> &'static str {
        match self {
            Self::Point => "points_m",
            Self::Number(name) | Self::Length(name) => name,
        }
    }

    /// What would have been accepted.
    pub fn requirement(&self) -> &'static str {
        match self {
            Self::Point => "must be finite and within +/-1e+08 m",
            Self::Number(_) => "must be a number (a step must be above 0)",
            Self::Length(_) => "has the wrong length",
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.parameter(), self.requirement())
    }
}

impl std::error::Error for Error {}
