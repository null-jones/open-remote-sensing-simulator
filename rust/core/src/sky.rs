//! The sky: its bases as tables (`orss.atmosphere.sky`) and the importance density of next-event
//! estimation (`orss.render.sampling.SkyImportance`), whose table Python builds. These use
//! `atan2`, `hypot`, `sin` and `cos`, which may differ from NumPy's in the last bit.

use std::f64::consts::PI;

use crate::Error;

/// One basis: the radiance of the sky towards a direction above the horizon.
pub enum Basis {
    Isotropic,
    /// `table[zenith bin * azimuth bins + azimuth bin]`, azimuth from the sun.
    Tabulated {
        solar_azimuth_deg: f64,
        /// Edges of the zenith bins, degrees, increasing.
        zenith_edges_deg: Vec<f64>,
        azimuth_bins: usize,
        table: Vec<f64>,
    },
}

impl Basis {
    /// What decides the bin of a direction, for a tabulated basis.
    fn layout(&self) -> Option<(f64, &[f64], usize)> {
        match self {
            Self::Isotropic => None,
            Self::Tabulated {
                solar_azimuth_deg,
                zenith_edges_deg,
                azimuth_bins,
                ..
            } => Some((*solar_azimuth_deg, zenith_edges_deg, *azimuth_bins)),
        }
    }

    /// Refuses a table of the wrong size.
    pub fn check(&self) -> Result<(), Error> {
        match self {
            Self::Isotropic => Ok(()),
            Self::Tabulated {
                solar_azimuth_deg,
                zenith_edges_deg,
                azimuth_bins,
                table,
            } => {
                if !solar_azimuth_deg.is_finite() || *azimuth_bins == 0 {
                    return Err(Error::Number("sky"));
                }
                if zenith_edges_deg.len() < 2
                    || Some(table.len()) != (zenith_edges_deg.len() - 1).checked_mul(*azimuth_bins)
                {
                    return Err(Error::Length("sky"));
                }
                Ok(())
            }
        }
    }
}

/// Zenith angle (at most 90) and azimuth clockwise from north of a unit direction, degrees.
#[inline]
fn angles_deg(d: [f64; 3]) -> (f64, f64) {
    let zenith = d[0].hypot(d[1]).atan2(d[2]).to_degrees().min(90.0);
    let azimuth = d[0].atan2(d[1]).to_degrees().rem_euclid(360.0);
    (zenith, azimuth)
}

/// The bin of a direction in a table of `edges` and `columns`, azimuth from the sun.
#[inline]
fn bin(angles: (f64, f64), solar_azimuth_deg: f64, edges: &[f64], columns: usize) -> usize {
    let rows = edges.len() - 1;
    let row = edges
        .partition_point(|&edge| edge <= angles.0)
        .saturating_sub(1)
        .min(rows - 1);
    let width = 360.0 / columns as f64;
    let turned = (angles.1 - solar_azimuth_deg + 0.5 * width).rem_euclid(360.0);
    let column = (turned / width).floor() as usize % columns;
    row * columns + column
}

/// The bases of a sky, and which of them share the layout of the one before.
#[derive(Default)]
pub struct Sky {
    bases: Vec<Basis>,
    /// Whether basis `i` has the bin of basis `i - 1` for every direction.
    alike: Vec<bool>,
}

impl Sky {
    /// # Errors
    /// A table of the wrong size.
    pub fn new(bases: Vec<Basis>) -> Result<Self, Error> {
        for basis in &bases {
            basis.check()?;
        }
        let alike = (0..bases.len())
            .map(|i| {
                i > 0 && bases[i].layout().is_some() && bases[i].layout() == bases[i - 1].layout()
            })
            .collect();
        Ok(Self { bases, alike })
    }

    /// How many bases there are.
    pub fn len(&self) -> usize {
        self.bases.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bases.is_empty()
    }

    /// The value of every basis towards `direction`, written into `out`; 0 below the horizon.
    ///
    /// The angles are worked out once, and a bin once for bases whose tables are laid out alike.
    pub fn values(&self, direction: [f32; 3], out: &mut [f32]) {
        let d = direction.map(f64::from);
        if d[2] <= 0.0 {
            out.fill(0.0);
            return;
        }
        let angles = angles_deg(d);
        let mut at = 0;
        for ((value, basis), &alike) in out.iter_mut().zip(&self.bases).zip(&self.alike) {
            *value = match basis {
                Basis::Isotropic => 1.0,
                Basis::Tabulated {
                    solar_azimuth_deg,
                    zenith_edges_deg,
                    azimuth_bins,
                    table,
                } => {
                    if !alike {
                        at = bin(angles, *solar_azimuth_deg, zenith_edges_deg, *azimuth_bins);
                    }
                    table[at] as f32
                }
            };
        }
    }
}

/// The histogram of `SkyImportance`: rows of equal cos(zenith), columns of azimuth.
pub struct Importance {
    n_mu: usize,
    n_azimuth: usize,
    probability: Vec<f64>,
    row_probability: Vec<f64>,
    row_cumulative: Vec<f64>,
    column_cumulative: Vec<f64>,
    /// Row r of the column table shifted by r, so that all rows are searched as one.
    steps: Vec<f64>,
    bin_solid_angle: f64,
}

impl Importance {
    pub fn new(
        n_mu: usize,
        n_azimuth: usize,
        probability: Vec<f64>,
        row_probability: Vec<f64>,
        row_cumulative: Vec<f64>,
        column_cumulative: Vec<f64>,
        bin_solid_angle: f64,
    ) -> Result<Self, Error> {
        let bins = n_mu.checked_mul(n_azimuth).filter(|&b| b > 0);
        if bins != Some(probability.len())
            || bins != Some(column_cumulative.len())
            || row_probability.len() != n_mu
            || row_cumulative.len() != n_mu + 1
        {
            return Err(Error::Length("sky_importance"));
        }
        let finite = probability
            .iter()
            .chain(&row_probability)
            .chain(&row_cumulative)
            .chain(&column_cumulative)
            .all(|v| v.is_finite());
        if !finite || !bin_solid_angle.is_finite() || bin_solid_angle <= 0.0 {
            return Err(Error::Number("sky_importance"));
        }
        let steps = column_cumulative
            .iter()
            .enumerate()
            .map(|(i, &c)| c + (i / n_azimuth) as f64)
            .collect();
        Ok(Self {
            n_mu,
            n_azimuth,
            probability,
            row_probability,
            row_cumulative,
            column_cumulative,
            steps,
            bin_solid_angle,
        })
    }

    /// A direction (east, north, up) and its density per steradian from two numbers.
    pub fn sample(&self, u: [f32; 2]) -> ([f32; 3], f32) {
        let (u0, u1) = (f64::from(u[0]), f64::from(u[1]));
        let row = self
            .row_cumulative
            .partition_point(|&c| c <= u0)
            .saturating_sub(1)
            .min(self.n_mu - 1);
        let mu_within =
            ((u0 - self.row_cumulative[row]) / self.row_probability[row]).clamp(0.0, 1.0);
        let found = self.steps.partition_point(|&c| c <= row as f64 + u1);
        let column = found
            .saturating_sub(row * self.n_azimuth)
            .min(self.n_azimuth - 1);
        let cumulative = &self.column_cumulative[row * self.n_azimuth..][..self.n_azimuth];
        let low = if column > 0 {
            cumulative[column - 1]
        } else {
            0.0
        };
        let width = cumulative[column] - low;
        let az_within = ((u1 - low) / width).clamp(0.0, 1.0);
        let mu = ((row as f64 + mu_within) / self.n_mu as f64).clamp(1e-6, 1.0);
        let azimuth_rad = (column as f64 + az_within) * (2.0 * PI / self.n_azimuth as f64);
        let sine = (1.0 - mu * mu).sqrt();
        let direction = [sine * azimuth_rad.sin(), sine * azimuth_rad.cos(), mu];
        let density = self.probability[row * self.n_azimuth + column] / self.bin_solid_angle;
        (direction.map(|c| c as f32), density as f32)
    }

    /// Density per steradian of a unit direction; 0 below the horizon.
    pub fn density(&self, direction: [f32; 3]) -> f32 {
        let d = direction.map(f64::from);
        if d[2] <= 0.0 {
            return 0.0;
        }
        let row = ((d[2] * self.n_mu as f64) as usize).min(self.n_mu - 1);
        let turn = (d[0].atan2(d[1]) / (2.0 * PI)).rem_euclid(1.0);
        let column = ((turn * self.n_azimuth as f64) as usize).min(self.n_azimuth - 1);
        (self.probability[row * self.n_azimuth + column] / self.bin_solid_angle) as f32
    }
}
