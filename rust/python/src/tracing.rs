//! The tracing loop of plain scenes (WP-1.16d1) as Python sees it: the pieces that the tests
//! compare against the Python tracer, and the loop itself.

use orss_kernel::net::{self, Net, Sobol};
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

/// Net number `numbers[0]` of each of `pixels` and, linked to it in blocks of a quarter, those
/// of `numbers[1..]`: the point of replicate `replicate` of every sample of the last one, written
/// into `out` (pixels * points * 2), and its order into `order` (pixels * points).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn net_points(
    py: Python<'_>,
    key: u64,
    pixels: PyBuffer<u64>,
    samples: usize,
    numbers: Vec<u64>,
    replicate: usize,
    order: PyBuffer<i64>,
    out: PyBuffer<f32>,
) -> PyResult<()> {
    let pixels = copy_in(py, &pixels)?;
    let size = samples.max(1).next_power_of_two();
    let count = pixels.len() * size;
    if numbers.is_empty() || order.item_count() != count || out.item_count() != 2 * count {
        return Err(input_error("out", "has the wrong length"));
    }
    if replicate >= 16 {
        return Err(input_error("replicate", "must be below 16"));
    }
    let mut placed = zeros::<i64>(count)?;
    let mut values = zeros::<f32>(2 * count)?;
    detached(py, || {
        let mut nets = numbers
            .iter()
            .map(|&number| Net::new(key, &pixels, samples, number))
            .collect::<Result<Vec<_>, _>>()?;
        let (first, rest) = nets.split_at_mut(1);
        if !rest.is_empty() {
            let mut others: Vec<(u64, &mut Net)> =
                numbers[1..].iter().copied().zip(rest.iter_mut()).collect();
            net::link_blocks(key, &pixels, &first[0], &mut others, 4)?;
        }
        let net = &nets[nets.len() - 1];
        let sobol = Sobol::new(size * (replicate + 1));
        for p in 0..pixels.len() {
            for s in 0..size {
                let at = p * size + s;
                placed[at] = net.index(p, s) as i64;
                let point = net.nested_point(p, s, replicate, &sobol);
                values[2 * at..2 * at + 2].copy_from_slice(&point);
            }
        }
        Ok(())
    })?;
    order.copy_from_slice(py, &placed)?;
    out.copy_from_slice(py, &values)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(stream_numbers, m)?)?;
    m.add_function(wrap_pyfunction!(net_points, m)?)?;
    Ok(())
}
