//! Three-component vectors, in the order of operations of the NumPy code.

pub type F3 = [f32; 3];
pub type D3 = [f64; 3];

#[inline]
pub fn dot(a: F3, b: F3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn neg(a: F3) -> F3 {
    [-a[0], -a[1], -a[2]]
}

/// `matrix @ vector` for a row-major 3 by 3 matrix.
#[inline]
pub fn apply(m: &[f64; 9], v: D3) -> D3 {
    std::array::from_fn(|i| m[3 * i] * v[0] + m[3 * i + 1] * v[1] + m[3 * i + 2] * v[2])
}

#[inline]
pub fn cross(a: D3, b: D3) -> D3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub fn unit(v: D3) -> D3 {
    let length = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let by = length.max(1e-300);
    [v[0] / by, v[1] / by, v[2] / by]
}
