//! The tracing loop of plain scenes (WP-1.16d1) as Python sees it: the pieces that the tests
//! compare against the Python tracer, and the loop itself.

use std::sync::Arc;

use orss_kernel::bsdf::{self, Material};
use orss_kernel::camera::Camera;
use orss_kernel::net::{self, Net, Sobol};
use orss_kernel::sky::{Basis, Importance, Sky};
use orss_kernel::stream;
use orss_kernel::texture::{Texels, Texture};
use pyo3::buffer::PyBuffer;
use pyo3::prelude::*;

use crate::{copy_in, core_error, detached, input_error, zeros};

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
    if samples > orss_kernel::net::MAX_POINTS || pixels.len() > 1 << 20 {
        return Err(input_error("samples", "is beyond what the core takes"));
    }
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

/// The camera as Python passes it: right, up, forward and position (relative), rows, columns,
/// gsd, altitude, orthographic, ceiling.
pub(crate) type CameraRow = (
    [f64; 3],
    [f64; 3],
    [f64; 3],
    [f64; 3],
    f64,
    f64,
    f64,
    f64,
    bool,
    f64,
);

pub(crate) fn camera_of(row: CameraRow) -> PyResult<Camera> {
    let (right, up, forward, position_m, rows, cols, gsd_m, altitude_m, orthographic, ceiling_m) =
        row;
    let camera = Camera {
        right,
        up,
        forward,
        position_m,
        rows,
        cols,
        gsd_m,
        altitude_m,
        orthographic,
        ceiling_m,
    };
    if !camera.is_finite() {
        return Err(input_error("camera", "must be finite"));
    }
    Ok(camera)
}

/// Camera rays through the image points `uv` (n, 2), written into `origin` and `direction`
/// (n * 3,).
#[pyfunction]
fn camera_rays(
    py: Python<'_>,
    camera: CameraRow,
    uv: PyBuffer<f64>,
    origin: PyBuffer<f32>,
    direction: PyBuffer<f32>,
) -> PyResult<()> {
    let camera = camera_of(camera)?;
    let uv = copy_in(py, &uv)?;
    let n = uv.len() / 2;
    if origin.item_count() != 3 * n || direction.item_count() != 3 * n {
        return Err(input_error("origin", "has the wrong length"));
    }
    let (mut o, mut d) = (zeros::<f32>(3 * n)?, zeros::<f32>(3 * n)?);
    detached(py, || {
        for i in 0..n {
            let (a, b) = camera.ray(uv[2 * i], uv[2 * i + 1]);
            o[3 * i..3 * i + 3].copy_from_slice(&a);
            d[3 * i..3 * i + 3].copy_from_slice(&b);
        }
        Ok(())
    })?;
    origin.copy_from_slice(py, &o)?;
    direction.copy_from_slice(py, &d)
}

/// A sky basis as Python passes it: `None` for isotropic, else solar azimuth, zenith edges,
/// azimuth bins and the table, row by row.
pub(crate) type BasisRow = Option<(f64, Vec<f64>, usize, Vec<f64>)>;

/// n_mu, n_azimuth, probability, row probability, row cumulative, column cumulative, bin solid
/// angle: the arrays of `orss.render.sampling.SkyImportance`.
pub(crate) type ImportanceRow = (usize, usize, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, f64);

pub(crate) fn bases_of(rows: Vec<BasisRow>) -> PyResult<Vec<Basis>> {
    rows.into_iter()
        .map(|row| {
            let basis = match row {
                None => Basis::Isotropic,
                Some((solar_azimuth_deg, zenith_edges_deg, azimuth_bins, table)) => {
                    Basis::Tabulated {
                        solar_azimuth_deg,
                        zenith_edges_deg,
                        azimuth_bins,
                        table,
                    }
                }
            };
            Ok(basis)
        })
        .collect()
}

pub(crate) fn importance_of(row: ImportanceRow) -> PyResult<Importance> {
    let (n_mu, n_azimuth, probability, rows, row_cumulative, column_cumulative, solid) = row;
    Importance::new(
        n_mu,
        n_azimuth,
        probability,
        rows,
        row_cumulative,
        column_cumulative,
        solid,
    )
    .map_err(core_error)
}

/// Directions and densities of the sky's importance table from the numbers `u` (n, 2), and the
/// density and the bases' values of the directions `towards` (m, 3).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn sky_sample(
    py: Python<'_>,
    importance: ImportanceRow,
    bases: Vec<BasisRow>,
    u: PyBuffer<f32>,
    direction: PyBuffer<f32>,
    density: PyBuffer<f32>,
    towards: PyBuffer<f32>,
    towards_density: PyBuffer<f32>,
    values: PyBuffer<f32>,
) -> PyResult<()> {
    let importance = importance_of(importance)?;
    let bases = Sky::new(bases_of(bases)?).map_err(core_error)?;
    let u = copy_in(py, &u)?;
    let towards = copy_in(py, &towards)?;
    let (n, m, j) = (u.len() / 2, towards.len() / 3, bases.len());
    if direction.item_count() != 3 * n
        || density.item_count() != n
        || towards_density.item_count() != m
        || values.item_count() != m * j
    {
        return Err(input_error("direction", "has the wrong length"));
    }
    let (mut d, mut p) = (zeros::<f32>(3 * n)?, zeros::<f32>(n)?);
    let (mut q, mut v) = (zeros::<f32>(m)?, zeros::<f32>(m * j)?);
    detached(py, || {
        for i in 0..n {
            let (towards, density) = importance.sample([u[2 * i], u[2 * i + 1]]);
            d[3 * i..3 * i + 3].copy_from_slice(&towards);
            p[i] = density;
        }
        for i in 0..m {
            let at = [towards[3 * i], towards[3 * i + 1], towards[3 * i + 2]];
            q[i] = importance.density(at);
            bases.values(at, &mut v[i * j..(i + 1) * j]);
        }
        Ok(())
    })?;
    direction.copy_from_slice(py, &d)?;
    density.copy_from_slice(py, &p)?;
    towards_density.copy_from_slice(py, &q)?;
    values.copy_from_slice(py, &v)
}

/// A material as Python passes it: whether a leaf, the two spectra (-1: none) and the weight of
/// the second.
/// Leaf, first and second spectrum (-1: none), mix, and the textures of the scale, tint and mix
/// maps (-1: none).
pub(crate) type MaterialRow = (bool, i64, i64, f32, i64, i64, i64);

pub(crate) fn material_of(row: MaterialRow) -> PyResult<Material> {
    let (leaf, first, second, mix, scale, tint, weight) = row;
    let map = |t: i64| match t {
        -1 => Ok(None),
        _ => u32::try_from(t)
            .map(Some)
            .map_err(|_| input_error("materials", "has a texture out of range")),
    };
    let symbol = |s: i64| match s {
        -1 => Ok(bsdf::NO_SYMBOL),
        _ => u32::try_from(s).map_err(|_| input_error("materials", "has a symbol out of range")),
    };
    Ok(Material {
        leaf,
        first: symbol(first)?,
        second: symbol(second)?,
        mix,
        scale: map(scale)?,
        tint: map(tint)?,
        weight: map(weight)?,
    })
}

/// For one material and picked `symbol`: the sampled directions, symbols, factors and densities
/// of the surfaces with normals `normals` (n, 3) and numbers `u` (n, 3).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn surface_sample(
    py: Python<'_>,
    material: MaterialRow,
    symbol: u32,
    normals: PyBuffer<f32>,
    u: PyBuffer<f32>,
    direction: PyBuffer<f32>,
    symbols: PyBuffer<i64>,
    factor: PyBuffer<f32>,
    density: PyBuffer<f32>,
) -> PyResult<()> {
    let material = material_of(material)?;
    let (normals, u) = (copy_in(py, &normals)?, copy_in(py, &u)?);
    let n = normals.len() / 3;
    if u.len() != 3 * n
        || direction.item_count() != 3 * n
        || symbols.item_count() != n
        || factor.item_count() != n
        || density.item_count() != n
    {
        return Err(input_error("direction", "has the wrong length"));
    }
    let mut d = zeros::<f32>(3 * n)?;
    let mut s = zeros::<i64>(n)?;
    let (mut f, mut p) = (zeros::<f32>(n)?, zeros::<f32>(n)?);
    detached(py, || {
        for i in 0..n {
            let normal = [normals[3 * i], normals[3 * i + 1], normals[3 * i + 2]];
            let numbers = [u[3 * i], u[3 * i + 1], u[3 * i + 2]];
            let (towards, picked, weight) = bsdf::sample(&material, symbol, normal, numbers);
            d[3 * i..3 * i + 3].copy_from_slice(&towards);
            s[i] = i64::from(picked);
            f[i] = weight;
            p[i] = bsdf::density(material.leaf, normal, towards);
        }
        Ok(())
    })?;
    direction.copy_from_slice(py, &d)?;
    symbols.copy_from_slice(py, &s)?;
    factor.copy_from_slice(py, &f)?;
    density.copy_from_slice(py, &p)
}

/// For tests: one texture, looked up at the coordinates `uv` (n, 2).
#[pyfunction]
fn texture_sample(
    py: Python<'_>,
    texture: (usize, usize, Vec<f32>),
    values: PyBuffer<f32>,
    uv: PyBuffer<f32>,
    out: PyBuffer<f32>,
) -> PyResult<()> {
    let (height, width, table) = texture;
    let texels = Arc::new(Texels::Values(copy_in(py, &values)?));
    let texture = Texture::new(height, width, texels, table).map_err(core_error)?;
    let uv = copy_in(py, &uv)?;
    let (pairs, rest) = uv.as_chunks::<2>();
    if !rest.is_empty() || out.item_count() != pairs.len() {
        return Err(input_error("uv", "has the wrong length"));
    }
    let sampled: Vec<f32> = pairs.iter().map(|&at| texture.sample(at)).collect();
    out.copy_from_slice(py, &sampled)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(texture_sample, m)?)?;
    m.add_function(wrap_pyfunction!(stream_numbers, m)?)?;
    m.add_function(wrap_pyfunction!(net_points, m)?)?;
    m.add_function(wrap_pyfunction!(camera_rays, m)?)?;
    m.add_function(wrap_pyfunction!(surface_sample, m)?)?;
    m.add_function(wrap_pyfunction!(sky_sample, m)?)?;
    Ok(())
}
