//! The per-point computations of ORSS, in plain Rust: no Python, no `unsafe`, no threads of
//! its own, no dependencies.
//!
//! Every function here repeats a function of the Python package, in the same order of
//! operations, using only `+ - * /`, `floor`, the square root and wrapping integer arithmetic.
//! Anything that needs another function (cosine, sine, a power) is worked out by Python and
//! passed in. Both sides then have the same constants, and Rust, like NumPy's loops, does not
//! fuse a multiplication and an addition.

pub mod bsdf;
pub mod camera;
mod error;
pub mod geometry;
pub mod histories;
pub mod layers;
pub mod net;
pub mod noise;
pub mod sky;
pub mod stream;
pub mod texture;
pub mod trace;
pub mod trig;
pub mod truth;
pub mod vec;

pub use error::Error;
