//! Lambertian and leaf surfaces, and mixtures of two Lambertians (`orss.render.tracer._sample`,
//! `_bsdf_density` and `_faces`). Single precision as there; `sin` and `cos` of `f32` may differ
//! from NumPy's in the last bit.

use std::f32::consts::PI;

use crate::trig;
use crate::vec::{self, F3};

/// No second spectrum.
pub const NO_SYMBOL: u32 = u32::MAX;

/// A row of the material table (`orss.render.materials.MaterialTable`), without maps.
#[derive(Debug, Clone, Copy)]
pub struct Material {
    /// A thin leaf: `first` is its reflectance, `second` its transmittance.
    pub leaf: bool,
    pub first: u32,
    /// The second spectrum, or [`NO_SYMBOL`].
    pub second: u32,
    /// The weight of the second spectrum of a mixture.
    pub mix: f32,
    /// The maps of the row, as indices of the scene's textures: of the weight, of the first
    /// spectrum of a mixture, and of the second's weight.
    pub scale: Option<u32>,
    pub tint: Option<u32>,
    pub weight: Option<u32>,
}

impl Material {
    /// Whether the row scatters as one Lambertian lobe without a map.
    #[inline]
    pub fn diffuse(&self) -> bool {
        !self.leaf && self.scale.is_none() && self.tint.is_none() && self.weight.is_none()
    }

    /// The second spectrum of a mixture's records: the first where there is no mixture.
    #[inline]
    pub fn mixed(&self) -> u32 {
        self.mixed_at(self.mix)
    }

    /// The same where a map gives the weight `mix`.
    #[inline]
    pub fn mixed_at(&self, mix: f32) -> u32 {
        if mix > 0.0 { self.second } else { self.first }
    }
}

/// Whether light from `towards` reaches the viewed side of a surface, or a leaf's back.
#[inline]
pub fn faces(leaf: bool, geometric: F3, shading: F3, towards: F3) -> bool {
    let cosine = vec::dot(shading, towards);
    let side = vec::dot(geometric, towards);
    (side > 0.0 && cosine > 0.0) || (leaf && side < 0.0 && cosine < 0.0)
}

/// The direction at polar angle `cos_theta` and azimuth `phi` about the unit normal `n`
/// (the frame of Duff et al., JCGT 6(1), 2017).
#[inline]
pub fn local_to_world(n: F3, cos_theta: f32, phi: f32) -> F3 {
    let sign: f32 = if n[2] >= 0.0 { 1.0 } else { -1.0 };
    let a = -1.0 / (sign + n[2]);
    let b = n[0] * n[1] * a;
    let t = [1.0 + sign * (n[0] * n[0]) * a, sign * b, -sign * n[0]];
    let bt = [b, sign + n[1] * n[1] * a, -n[1]];
    let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
    let (x, y) = (sin_theta * trig::cos(phi), sin_theta * trig::sin(phi));
    std::array::from_fn(|k| t[k] * x + bt[k] * y + n[k] * cos_theta)
}

/// The next direction from the numbers `u` (of the surface), the spectrum of the sampled term
/// (`symbol`: the one picked for a mixture) and its weight without the spectrum.
#[inline]
pub fn sample(material: &Material, symbol: u32, n: F3, u: [f32; 3]) -> (F3, u32, f32) {
    let mut direction = local_to_world(n, (1.0 - u[0]).sqrt(), 2.0 * PI * u[1]);
    if !material.leaf {
        return (direction, symbol, 1.0);
    }
    if u[2] < 0.5 {
        let along = vec::dot(direction, n);
        for k in 0..3 {
            direction[k] -= 2.0 * along * n[k];
        }
        return (direction, material.second, 2.0);
    }
    (direction, symbol, 2.0)
}

/// Density per steradian with which [`sample`] draws `wi`.
#[inline]
pub fn density(leaf: bool, n: F3, wi: F3) -> f32 {
    let cosine = vec::dot(n, wi);
    if leaf {
        cosine.abs() * (0.5 / std::f64::consts::PI) as f32
    } else {
        cosine.max(0.0) * (1.0 / std::f64::consts::PI) as f32
    }
}
