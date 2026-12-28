//! `orss_core`, the compiled module behind `orss` (ADR-0006). It checks, copies and calls
//! `orss_kernel`; `orss.rust_core` says whether it is used.
//!
//! Arrays come in and go out through Python's buffer protocol and are copied while the
//! interpreter lock is held. The computation runs without the lock and without threads of its
//! own, so the caller's threads decide the parallelism and cannot change a result.

use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind};

use orss_kernel::noise::{self, Fractal, Levels, Octave};
use pyo3::buffer::{Element, PyBuffer};
use pyo3::create_exception;
use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;

// Arguments: kind ("input" or "panic"), the parameter and what would be valid.
create_exception!(orss_core, CoreError, PyValueError);
// A tile of the tracing loop would hold more than its budget.
create_exception!(orss_core, BudgetError, CoreError);

/// An octave: key, cos/scale, sin/scale, the two offsets, amplitude.
type OctaveRow = (u64, f64, f64, f64, f64, f64);

fn octaves(rows: Vec<OctaveRow>) -> Vec<Octave> {
    let octave = |(key, cos_per_m, sin_per_m, u, v, amplitude)| Octave {
        key,
        cos_per_m,
        sin_per_m,
        shift: [u, v],
        amplitude,
    };
    rows.into_iter().map(octave).collect()
}

mod scene;
mod tile;
mod tracing;

pub(crate) fn core_error(error: orss_kernel::Error) -> PyErr {
    if error == orss_kernel::Error::Budget {
        return BudgetError::new_err((
            "input",
            error.parameter().to_owned(),
            error.requirement().to_owned(),
        ));
    }
    input_error(error.parameter(), error.requirement())
}

pub(crate) fn input_error(parameter: &str, requirement: &str) -> PyErr {
    CoreError::new_err(("input", parameter.to_owned(), requirement.to_owned()))
}

pub(crate) fn zeros<T: Clone + Default>(len: usize) -> PyResult<Vec<T>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| PyMemoryError::new_err("the Rust core could not allocate its copy"))?;
    values.resize(len, T::default());
    Ok(values)
}

pub(crate) fn copy_in<T: Element + Clone + Default>(
    py: Python<'_>,
    buffer: &PyBuffer<T>,
) -> PyResult<Vec<T>> {
    let mut values = zeros(buffer.item_count())?;
    buffer.copy_to_slice(py, &mut values)?;
    Ok(values)
}

fn points_in(py: Python<'_>, points_m: &PyBuffer<f64>) -> PyResult<Vec<f64>> {
    if points_m.dimensions() != 2 || points_m.shape()[1] != 2 {
        return Err(input_error("points_m", "must have shape (n, 2)"));
    }
    copy_in(py, points_m)
}

fn message_of(panic: &(dyn Any + Send)) -> String {
    let text = panic.downcast_ref::<&str>().map(|s| (*s).to_owned());
    text.or_else(|| panic.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "no message".to_owned())
}

/// Runs `work` without the interpreter lock; a panic becomes a `CoreError`.
pub(crate) fn detached<T: Send>(
    py: Python<'_>,
    work: impl FnOnce() -> Result<T, orss_kernel::Error> + Send,
) -> PyResult<T> {
    let outcome = py.detach(|| catch_unwind(AssertUnwindSafe(work)));
    match outcome {
        Ok(Ok(value)) => Ok(value),
        Ok(Err(error)) => Err(core_error(error)),
        Err(panic) => Err(CoreError::new_err((
            "panic",
            String::new(),
            message_of(panic.as_ref()),
        ))),
    }
}

/// The fractal noise at `points_m` (n, 2), written into `out` (n,).
#[pyfunction]
fn fractal(
    py: Python<'_>,
    points_m: PyBuffer<f64>,
    gradient_x: PyBuffer<f64>,
    gradient_y: PyBuffer<f64>,
    rows: Vec<OctaveRow>,
    out: PyBuffer<f64>,
) -> PyResult<()> {
    let points = points_in(py, &points_m)?;
    let (gx, gy) = (copy_in(py, &gradient_x)?, copy_in(py, &gradient_y)?);
    let octaves = octaves(rows);
    let mut values = zeros(out.item_count())?;
    detached(py, || {
        let noise = Fractal::new(&gx, &gy, &octaves)?;
        noise::fractal(&noise, &points, &mut values)
    })?;
    out.copy_from_slice(py, &values)
}

/// The fractal noise mapped to [0, 1] by its distribution table, written into `out` (n,).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn uniform(
    py: Python<'_>,
    points_m: PyBuffer<f64>,
    gradient_x: PyBuffer<f64>,
    gradient_y: PyBuffer<f64>,
    rows: Vec<OctaveRow>,
    low: f64,
    step: f64,
    levels: PyBuffer<f64>,
    out: PyBuffer<f64>,
) -> PyResult<()> {
    let points = points_in(py, &points_m)?;
    let (gx, gy) = (copy_in(py, &gradient_x)?, copy_in(py, &gradient_y)?);
    let table = copy_in(py, &levels)?;
    let octaves = octaves(rows);
    let mut values = zeros(out.item_count())?;
    detached(py, || {
        let noise = Fractal::new(&gx, &gy, &octaves)?;
        let levels = Levels::new(low, step, &table)?;
        noise::uniform(&noise, &levels, &points, &mut values)
    })?;
    out.copy_from_slice(py, &values)
}

/// The points moved by `amplitude_m` times two noise fields, written into `out` (n, 2).
#[pyfunction]
fn warp(
    py: Python<'_>,
    points_m: PyBuffer<f64>,
    gradient_x: PyBuffer<f64>,
    gradient_y: PyBuffer<f64>,
    rows: Vec<OctaveRow>,
    amplitude_m: f64,
    out: PyBuffer<f64>,
) -> PyResult<()> {
    let points = points_in(py, &points_m)?;
    let (gx, gy) = (copy_in(py, &gradient_x)?, copy_in(py, &gradient_y)?);
    let octaves = octaves(rows);
    let mut values = zeros(out.item_count())?;
    detached(py, || {
        let noise = Fractal::new(&gx, &gy, &octaves)?;
        noise::warp(&noise, amplitude_m, &points, &mut values)
    })?;
    out.copy_from_slice(py, &values)
}

/// Panics on purpose, so that a test can prove that a panic arrives as an exception.
#[pyfunction]
fn _panic(py: Python<'_>) -> PyResult<()> {
    detached(py, || -> Result<(), orss_kernel::Error> {
        panic!("asked to by a test")
    })
}

/// Of the functions below and in the other files: `orss.rust_core` takes a core with another one
/// for outdated. Raise it, there and here, with every change of a name, argument, row or key.
const INTERFACE_VERSION: u32 = 1;

/// The version as Python writes it (`0.1.0.dev0` for Cargo's `0.1.0-dev.0`).
fn python_version() -> String {
    env!("CARGO_PKG_VERSION").replace("-dev.", ".dev")
}

#[pymodule]
fn orss_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", python_version())?;
    m.add("INTERFACE_VERSION", INTERFACE_VERSION)?;
    m.add("CoreError", m.py().get_type::<CoreError>())?;
    m.add("BudgetError", m.py().get_type::<BudgetError>())?;
    m.add_function(wrap_pyfunction!(fractal, m)?)?;
    m.add_function(wrap_pyfunction!(uniform, m)?)?;
    m.add_function(wrap_pyfunction!(warp, m)?)?;
    m.add_function(wrap_pyfunction!(_panic, m)?)?;
    tracing::register(m)?;
    scene::register(m)?;
    Ok(())
}
