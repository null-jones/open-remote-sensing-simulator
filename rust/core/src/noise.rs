//! The noise of `orss.scene.surface.noise`: gradient noise on the simplex lattice, its fractal
//! sum, the map to a uniform value and domain warping. The Python module has the references.
//!
//! Points are pairs `x0, y0, x1, y1, ...` in metres.

use crate::Error;

/// Largest absolute world coordinate accepted, in metres (`MAX_COORDINATE_M` in Python).
pub const MAX_COORDINATE_M: f64 = 1.0e8;

const M1: u64 = 0xBF58_476D_1CE4_E5B9;
const M2: u64 = 0x94D0_49BB_1331_11EB;
const KX: u64 = 0x9E37_79B9_7F4A_7C15;
const KY: u64 = 0xC2B2_AE3D_27D4_EB4F;
const NOISE_GAIN: f64 = 70.0;
/// Below the last level, so that the level above it exists.
const TOP_MARGIN: f64 = 1.000001;

/// One octave of a fractal sum, with everything that depends on the seed already worked out.
#[derive(Debug, Clone, Copy)]
pub struct Octave {
    /// The hash key of the octave's lattice.
    pub key: u64,
    /// `cos(angle) / scale_m`.
    pub cos_per_m: f64,
    /// `sin(angle) / scale_m`.
    pub sin_per_m: f64,
    /// Offset in lattice units.
    pub shift: [f64; 2],
    /// Weight of the octave.
    pub amplitude: f64,
}

/// A fractal sum of octaves over one table of gradient directions.
#[derive(Debug, Clone, Copy)]
pub struct Fractal<'a> {
    gradient_x: &'a [f64; 256],
    gradient_y: &'a [f64; 256],
    octaves: &'a [Octave],
}

impl<'a> Fractal<'a> {
    /// Checks the lengths of the gradient tables and that their numbers are finite.
    pub fn new(
        gradient_x: &'a [f64],
        gradient_y: &'a [f64],
        octaves: &'a [Octave],
    ) -> Result<Self, Error> {
        let table = |values: &'a [f64]| -> Result<&'a [f64; 256], Error> {
            let fixed: &[f64; 256] = values.try_into().map_err(|_| Error::Length("gradients"))?;
            if fixed.iter().all(|v| v.is_finite()) {
                Ok(fixed)
            } else {
                Err(Error::Number("gradients"))
            }
        };
        // An infinite cos/scale is what Python makes of a tiny scale, so only NaN is refused.
        let nan = |o: &Octave| {
            [
                o.cos_per_m,
                o.sin_per_m,
                o.shift[0],
                o.shift[1],
                o.amplitude,
            ]
            .iter()
            .any(|v| v.is_nan())
        };
        if octaves.iter().any(nan) {
            return Err(Error::Number("octaves"));
        }
        Ok(Self {
            gradient_x: table(gradient_x)?,
            gradient_y: table(gradient_y)?,
            octaves,
        })
    }

    /// `N` (1 or 2) independent noises at one point of a lattice for the price of one hash.
    #[inline]
    fn simplex<const N: usize>(&self, x: f64, y: f64, key: u64) -> [f64; N] {
        let root = 3.0_f64.sqrt();
        let (skew_by, unskew_by) = ((root - 1.0) / 2.0, (3.0 - root) / 6.0);
        let skew = (x + y) * skew_by;
        let (i, j) = ((x + skew).floor(), (y + skew).floor());
        let unskew = (i + j) * unskew_by;
        let (x0, y0) = (x - (i - unskew), y - (j - unskew));
        let step_x = x0 > y0;
        let (sx, sy) = if step_x { (1.0, 0.0) } else { (0.0, 1.0) };
        // `as` saturates far outside the range of i64 and maps NaN to 0.
        let base = (i as i64 as u64)
            .wrapping_mul(KX)
            .wrapping_add((j as i64 as u64).wrapping_mul(KY));
        let corners = [
            (base, x0, y0),
            (
                base.wrapping_add(if step_x { KX } else { KY }),
                x0 - sx + unskew_by,
                y0 - sy + unskew_by,
            ),
            (
                base.wrapping_add(KX).wrapping_add(KY),
                x0 - 1.0 + 2.0 * unskew_by,
                y0 - 1.0 + 2.0 * unskew_by,
            ),
        ];
        let mut total = [0.0; N];
        for (hash, dx, dy) in corners {
            let mut falloff = 0.5 - (dx * dx + dy * dy);
            // Not `f64::max`, which would turn a NaN into 0 where NumPy keeps it.
            if falloff < 0.0 {
                falloff = 0.0;
            }
            falloff *= falloff;
            falloff *= falloff;
            let mut h = hash.wrapping_add(key);
            h ^= h >> 32;
            h = h.wrapping_mul(M1);
            h ^= h >> 29;
            h = h.wrapping_mul(M2);
            for (component, sum) in total.iter_mut().enumerate() {
                let index = (h >> (56 - 8 * component)) as usize & 255;
                let slope = self.gradient_x[index] * dx + self.gradient_y[index] * dy;
                *sum += slope * falloff;
            }
        }
        total.map(|t| t * NOISE_GAIN)
    }

    /// The fractal sum at one point in metres.
    #[inline]
    fn at<const N: usize>(&self, x: f64, y: f64) -> [f64; N] {
        let mut total = [0.0; N];
        for o in self.octaves {
            let u = x * o.cos_per_m - y * o.sin_per_m + o.shift[0];
            let v = x * o.sin_per_m + y * o.cos_per_m + o.shift[1];
            let value = self.simplex::<N>(u, v, o.key);
            for (sum, value) in total.iter_mut().zip(value) {
                *sum += o.amplitude * value;
            }
        }
        total
    }
}

fn check_points(points_m: &[f64], out: usize, per_point: usize) -> Result<(), Error> {
    if !points_m.len().is_multiple_of(2) {
        return Err(Error::Length("points_m"));
    }
    if out != points_m.len() / 2 * per_point {
        return Err(Error::Length("out"));
    }
    // False for NaN too.
    if points_m.iter().all(|v| v.abs() <= MAX_COORDINATE_M) {
        Ok(())
    } else {
        Err(Error::Point)
    }
}

/// The distribution function of the noise at evenly spaced values.
#[derive(Debug, Clone, Copy)]
pub struct Levels<'a> {
    low: f64,
    step: f64,
    levels: &'a [f64],
}

impl<'a> Levels<'a> {
    /// `levels[k]` is the distribution function at `low + k * step`.
    pub fn new(low: f64, step: f64, levels: &'a [f64]) -> Result<Self, Error> {
        if levels.len() < 2 {
            return Err(Error::Length("levels"));
        }
        if !(low.is_finite() && step.is_finite() && step > 0.0) {
            return Err(Error::Number("step"));
        }
        Ok(Self { low, step, levels })
    }

    #[inline]
    fn at(&self, value: f64) -> f64 {
        let top = self.levels.len() as f64 - TOP_MARGIN;
        // `clamp` keeps a NaN, which then gives NaN.
        let at = ((value - self.low) / self.step).clamp(0.0, top);
        let below = at as usize;
        let lower = self.levels[below];
        (at - below as f64) * (self.levels[below + 1] - lower) + lower
    }
}

/// The fractal noise at each point, into `out` (one value a point).
pub fn fractal(noise: &Fractal<'_>, points_m: &[f64], out: &mut [f64]) -> Result<(), Error> {
    check_points(points_m, out.len(), 1)?;
    for (&[x, y], value) in points_m.as_chunks::<2>().0.iter().zip(out) {
        [*value] = noise.at::<1>(x, y);
    }
    Ok(())
}

/// The fractal noise mapped to a value uniform on [0, 1], into `out` (one value a point).
pub fn uniform(
    noise: &Fractal<'_>,
    levels: &Levels<'_>,
    points_m: &[f64],
    out: &mut [f64],
) -> Result<(), Error> {
    check_points(points_m, out.len(), 1)?;
    for (&[x, y], value) in points_m.as_chunks::<2>().0.iter().zip(out) {
        let [raw] = noise.at::<1>(x, y);
        *value = levels.at(raw);
    }
    Ok(())
}

/// Each point moved by `amplitude_m` times two noise fields, into `out` (two values a point).
pub fn warp(
    noise: &Fractal<'_>,
    amplitude_m: f64,
    points_m: &[f64],
    out: &mut [f64],
) -> Result<(), Error> {
    if !amplitude_m.is_finite() {
        return Err(Error::Number("amplitude_m"));
    }
    check_points(points_m, out.len(), 2)?;
    let moved = out.as_chunks_mut::<2>().0.iter_mut();
    for (&[x, y], moved) in points_m.as_chunks::<2>().0.iter().zip(moved) {
        let [dx, dy] = noise.at::<2>(x, y);
        *moved = [x + amplitude_m * dx, y + amplitude_m * dy];
    }
    Ok(())
}
