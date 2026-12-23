//! What the core refuses.

use std::fmt;

/// An input the core does not take. The names are those of the Python arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// A coordinate that is not finite or lies beyond [`crate::noise::MAX_COORDINATE_M`].
    Point,
    /// A number that may not be NaN, or must be finite, is not.
    Number(&'static str),
    /// Fractions of a whole that do not add up to 1.
    Sum(&'static str),
    /// An array of the wrong length.
    Length(&'static str),
    /// An index that points outside its table.
    Index(&'static str),
    /// More than the core takes, or more memory than it may use.
    Limit(&'static str),
    /// The tile would hold more than its byte budget.
    Budget,
}

impl Error {
    /// The argument that was wrong.
    pub fn parameter(&self) -> &'static str {
        match self {
            Self::Point => "points_m",
            Self::Budget => "memory",
            Self::Sum(name)
            | Self::Number(name)
            | Self::Length(name)
            | Self::Index(name)
            | Self::Limit(name) => name,
        }
    }

    /// What would have been accepted.
    pub fn requirement(&self) -> &'static str {
        match self {
            Self::Point => "must be finite and within +/-1e+08 m",
            Self::Number(_) => "must be a number (a step must be above 0)",
            Self::Sum(_) => "must add up to 1 at every hit",
            Self::Length(_) => "has the wrong length",
            Self::Index(_) => "has an index outside its table",
            Self::Limit(_) => "is beyond what the core takes",
            Self::Budget => "is more than the tile may hold",
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.parameter(), self.requirement())
    }
}

impl std::error::Error for Error {}
