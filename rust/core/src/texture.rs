//! Greyscale maps over a surface's `(u, v)` (`orss.render.materials.sample_texture`): row 0 is
//! `v = 1`, column 0 is `u = 0`, and they repeat.

use std::sync::Arc;

use crate::Error;

/// The texels of one image, shared by the textures made of it.
pub enum Texels {
    Values(Vec<f32>),
    /// 8-bit levels, which a texture's table gives values to.
    Levels(Vec<u8>),
}

pub struct Texture {
    height: usize,
    width: usize,
    texels: Arc<Texels>,
    /// The value of each of the 256 levels; unused for values.
    table: Vec<f32>,
}

impl Texture {
    /// # Errors
    /// An empty map, texels that do not fill it, levels without a table of 256 entries, or a
    /// value that is not finite.
    pub fn new(
        height: usize,
        width: usize,
        texels: Arc<Texels>,
        table: Vec<f32>,
    ) -> Result<Self, Error> {
        let count = match texels.as_ref() {
            Texels::Values(values) => values.len(),
            Texels::Levels(levels) => levels.len(),
        };
        if count == 0 || height.checked_mul(width) != Some(count) {
            return Err(Error::Length("texture"));
        }
        let finite = match texels.as_ref() {
            Texels::Values(values) => values.iter().all(|v| v.is_finite()),
            Texels::Levels(_) => {
                if table.len() != 256 {
                    return Err(Error::Length("texture table"));
                }
                table.iter().all(|v| v.is_finite())
            }
        };
        if !finite {
            return Err(Error::Number("texture"));
        }
        Ok(Self {
            height,
            width,
            texels,
            table,
        })
    }

    #[inline]
    fn at(&self, row: usize, column: usize) -> f32 {
        let i = row * self.width + column;
        match self.texels.as_ref() {
            Texels::Values(values) => values[i],
            Texels::Levels(levels) => self.table[usize::from(levels[i])],
        }
    }

    /// Bilinear look-up at `uv`, in the arithmetic of the Python one (`f64`, rounded once).
    /// Coordinates beyond the integers land at an end, as NumPy does on Arm.
    pub fn sample(&self, uv: [f32; 2]) -> f32 {
        let x = f64::from(uv[0]) * self.width as f64 - 0.5;
        let y = (1.0 - f64::from(uv[1])) * self.height as f64 - 0.5;
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let wrap = |at: f64, size: usize| (at as i64).rem_euclid(size as i64) as usize;
        let (c0, r0) = (wrap(x0, self.width), wrap(y0, self.height));
        let (c1, r1) = ((c0 + 1) % self.width, (r0 + 1) % self.height);
        let at = |r: usize, c: usize| f64::from(self.at(r, c));
        let top = at(r0, c0) * (1.0 - fx) + at(r0, c1) * fx;
        let bottom = at(r1, c0) * (1.0 - fx) + at(r1, c1) * fx;
        (top * (1.0 - fy) + bottom * fy) as f32
    }
}
