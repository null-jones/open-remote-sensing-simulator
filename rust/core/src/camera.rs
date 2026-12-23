//! Camera rays (`orss.render.camera.Camera.rays` and the tracer's `_camera_paths`). Python works
//! out the axes and the position, which need sines and cosines.

/// A frame camera, its position relative to the render frame's origin.
#[derive(Debug, Clone, Copy)]
pub struct Camera {
    pub right: [f64; 3],
    pub up: [f64; 3],
    pub forward: [f64; 3],
    pub position_m: [f64; 3],
    pub rows: f64,
    pub cols: f64,
    pub gsd_m: f64,
    pub altitude_m: f64,
    pub orthographic: bool,
    /// Rays that look down from above this height start at it.
    pub ceiling_m: f64,
}

impl Camera {
    /// Whether every number is finite.
    pub fn is_finite(&self) -> bool {
        let scalars = [
            self.rows,
            self.cols,
            self.gsd_m,
            self.altitude_m,
            self.ceiling_m,
        ];
        [self.right, self.up, self.forward, self.position_m]
            .iter()
            .flatten()
            .chain(&scalars)
            .all(|v| v.is_finite())
    }

    /// Origin and direction of the ray through the image point `u` pixels across from the left
    /// edge and `v` down from the top.
    #[inline]
    pub fn ray(&self, u: f64, v: f64) -> ([f32; 3], [f32; 3]) {
        let x = (u - self.cols / 2.0) * self.gsd_m;
        let y = (self.rows / 2.0 - v) * self.gsd_m;
        let offset: [f64; 3] = std::array::from_fn(|k| x * self.right[k] + y * self.up[k]);
        let (mut origin, direction) = if self.orthographic {
            let origin = std::array::from_fn(|k| self.position_m[k] + offset[k]);
            (origin, self.forward)
        } else {
            let towards: [f64; 3] =
                std::array::from_fn(|k| self.forward[k] * self.altitude_m + offset[k]);
            let length = (towards[0] * towards[0]
                + towards[1] * towards[1]
                + towards[2] * towards[2])
                .sqrt();
            (self.position_m, towards.map(|c| c / length))
        };
        // start just above the scene, in f64, so that a distant camera loses no precision
        if direction[2] < 0.0 && origin[2] > self.ceiling_m {
            let distance = (self.ceiling_m - origin[2]) / direction[2];
            for k in 0..3 {
                origin[k] += distance * direction[k];
            }
        }
        (origin.map(|c| c as f32), direction.map(|c| c as f32))
    }
}
