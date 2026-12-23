//! The per-point computations of ORSS, in plain Rust: no Python, no `unsafe`, no threads of
//! its own, no dependencies.
//!
//! Every function here repeats a function of the Python package, in the same order of
//! operations. The noise uses only `+ - * /`, `floor`, the square root and wrapping integer
//! arithmetic, with other constants worked out by Python and passed in, and fuses nothing,
//! like NumPy's loops. The tracing loop also needs angles, sines and cosines: those of `f32`
//! are NumPy's own ([`trig`]), the rest the system's, within the tolerances of ADR-0006.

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
