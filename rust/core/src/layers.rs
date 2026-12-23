//! Layered surfaces (ADR-0002) in the loop: the marker rows of the material table, and the
//! split of the camera hit (`orss.render.split`).
//!
//! The area fractions of the materials at a hit, and the material picked there, are asked of the
//! caller in one place ([`Request`] and [`Answer`]), until the layers themselves are in Rust
//! (WP-1.16c).

use crate::Error;
use crate::bsdf::Material;
use crate::vec::D3;

/// One layered surface.
pub struct Entry {
    /// The material table row of each of its materials.
    pub rows: Vec<u32>,
    /// The class of each, or -1 for that of the ground or object.
    pub classes: Vec<i64>,
    /// The marker is itself the mixture of the materials: nothing is picked.
    pub mixed: bool,
    /// The marker is the mapped material itself, with the others (dirt) in its spectra: the
    /// first of the materials stands for what the marker shows.
    pub under_map: bool,
}

/// The layered surfaces of a scene; empty where it has none.
#[derive(Default)]
pub struct Layers {
    /// Per material table row: its entry, or -1.
    pub entry_of: Vec<i32>,
    pub entries: Vec<Entry>,
}

impl Layers {
    /// Refuses indices outside their tables.
    pub fn check(&self, n_rows: usize, n_classes: usize) -> Result<(), Error> {
        if self.entries.is_empty() {
            return Ok(());
        }
        if self.entry_of.len() != n_rows {
            return Err(Error::Length("entry_of"));
        }
        let entries = self.entries.len() as i64;
        if self.entry_of.iter().any(|&e| i64::from(e) >= entries) {
            return Err(Error::Index("entry_of"));
        }
        for entry in &self.entries {
            if entry.rows.is_empty() || entry.classes.len() != entry.rows.len() {
                return Err(Error::Length("layered materials"));
            }
            // a marker may not stand for itself or for another marker
            let plain = |&row: &u32| (row as usize) < n_rows && self.entry_of[row as usize] < 0;
            if !entry.rows.iter().all(plain) {
                return Err(Error::Index("layered materials"));
            }
            if entry.classes.iter().any(|&c| c >= n_classes as i64) {
                return Err(Error::Index("layered classes"));
            }
        }
        Ok(())
    }

    /// The entry of material table row `row`, if it is a marker.
    #[inline]
    pub fn entry(&self, row: u32) -> Option<usize> {
        self.entry_of
            .get(row as usize)
            .and_then(|&e| usize::try_from(e).ok())
    }

    /// Whether any surface needs a random number to pick its material.
    pub fn picks(&self) -> bool {
        !self.entries.iter().all(|e| e.mixed)
    }

    /// The most materials a surface has: the width of [`Answer::fractions`].
    pub fn width(&self) -> usize {
        self.entries.iter().map(|e| e.rows.len()).max().unwrap_or(0)
    }
}

/// What the loop asks about the hits on layered surfaces.
#[derive(Default)]
pub struct Request {
    /// Per hit: the point relative to the scene's origin, the triangle and the instance (both
    /// -1 on the ground) and the marker's material table row.
    pub points_m: Vec<D3>,
    pub face: Vec<i64>,
    pub instance: Vec<i64>,
    pub material: Vec<i64>,
    /// Per pick to make: the hit it is made at and the random number in [0, 1). Empty where no
    /// surface picks. A split camera hit is picked at once for each way it is followed.
    pub source: Vec<i64>,
    pub pick: Vec<f64>,
}

/// The caller's answer.
pub struct Answer {
    /// (hits, [`Layers::width`]) area fractions, 0 beyond a surface's materials.
    pub fractions: Vec<f64>,
    /// Per pick: the material table row picked (the marker itself where nothing is picked).
    pub picked: Vec<i64>,
}

/// The spectra of a diffuse row and the part of the row that each is.
fn spectra_of(material: &Material) -> [(u32, f64); 2] {
    let mix = f64::from(material.mix);
    [(material.first, 1.0 - mix), (material.mixed(), mix)]
}

/// The spectra that stand for the picked one at a camera hit, and their shares (each list adds
/// up to 1), appended to `pool`; nothing appended where the hit is not split: only a diffuse
/// pick with more than one diffuse spectrum there is (`orss.render.split.split_first_hits`).
pub fn split_shares(
    materials: &[Material],
    entry: &Entry,
    fractions: &[f64],
    picked: u32,
    pool: &mut Vec<(u16, f32)>,
) {
    if entry.mixed || !materials[picked as usize].diffuse() {
        return;
    }
    let start = pool.len();
    for (&row, &fraction) in entry.rows.iter().zip(fractions) {
        let material = &materials[row as usize];
        if !material.diffuse() || fraction == 0.0 {
            continue;
        }
        for (symbol, part) in spectra_of(material) {
            if part <= 0.0 {
                continue;
            }
            let symbol = symbol as u16;
            let at = match pool[start..].iter().position(|p| p.0 == symbol) {
                Some(at) => start + at,
                None => {
                    pool.push((symbol, 0.0));
                    pool.len() - 1
                }
            };
            pool[at].1 = (f64::from(pool[at].1) + fraction * part) as f32;
        }
    }
    let own = &mut pool[start..];
    if own.iter().filter(|p| p.1 > 0.0).count() < 2 {
        pool.truncate(start);
        return;
    }
    // ascending by spectrum, so that the sum is taken in the order of the Python tracer's row
    own.sort_unstable_by_key(|p| p.0);
    let sum = own.iter().fold(0.0f32, |a, p| a + p.1).max(1e-30);
    for part in own {
        part.1 /= sum;
    }
}
