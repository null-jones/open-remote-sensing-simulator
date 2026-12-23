//! The tracing loop of plain scenes (WP-1.16d1) as Python sees it: the pieces that the tests
//! compare against the Python tracer, and the loop itself.

use orss_kernel::stream;
use pyo3::buffer::PyBuffer;
use pyo3::prelude::*;

use crate::{copy_in, detached, input_error, zeros};

/// The stream of each (pixel, sample, replicate) and its numbers of `count` dimensions from
/// `dimension` of `bounce`, written into `streams` (n,) and `numbers` (n * count,).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn stream_numbers(
    py: Python<'_>,
    key: u64,
    pixel: PyBuffer<u64>,
    sample: PyBuffer<u64>,
    replicate: PyBuffer<u64>,
    bounce: u64,
    dimension: u64,
    count: u64,
    streams: PyBuffer<u64>,
    numbers: PyBuffer<f32>,
) -> PyResult<()> {
    let (pixel, sample, replicate) = (
        copy_in(py, &pixel)?,
        copy_in(py, &sample)?,
        copy_in(py, &replicate)?,
    );
    let n = pixel.len();
    if sample.len() != n || replicate.len() != n || streams.item_count() != n {
        return Err(input_error("sample", "has the wrong length"));
    }
    if count > stream::DIMENSIONS || Some(numbers.item_count()) != n.checked_mul(count as usize) {
        return Err(input_error("numbers", "has the wrong length"));
    }
    let mut of = zeros::<u64>(n)?;
    let mut values = zeros::<f32>(numbers.item_count())?;
    detached(py, || {
        for i in 0..n {
            let own = stream::sample_stream(key, pixel[i], sample[i]);
            of[i] = stream::replicate_stream(own, replicate[i]);
            for d in 0..count as usize {
                values[i * count as usize + d] =
                    stream::uniform(of[i], bounce, dimension + d as u64);
            }
        }
        Ok(())
    })?;
    streams.copy_from_slice(py, &of)?;
    numbers.copy_from_slice(py, &values)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(stream_numbers, m)?)?;
    Ok(())
}
