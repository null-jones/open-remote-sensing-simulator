//! The noise of `orss.scene.surface.noise`, one point at a time, in the same order of operations.

const M1: u64 = 0xBF58_476D_1CE4_E5B9;
const M2: u64 = 0x94D0_49BB_1331_11EB;
const KX: u64 = 0x9E37_79B9_7F4A_7C15;
const KY: u64 = 0xC2B2_AE3D_27D4_EB4F;

pub fn derive_seed(seed: u64, stream: u64) -> u64 {
    let mut v = seed.wrapping_add((stream + 1).wrapping_mul(KX));
    v = (v ^ (v >> 30)).wrapping_mul(M1);
    v = (v ^ (v >> 27)).wrapping_mul(M2);
    v ^ (v >> 31)
}

/// Cosines and sines of the 256 gradient directions, and the two constants of the lattice.
pub struct Lattice {
    gradient: [[f64; 2]; 256],
    skew: f64,
    unskew: f64,
}

impl Lattice {
    pub fn new(gradient: [[f64; 2]; 256]) -> Self {
        let root = 3.0_f64.sqrt();
        Self {
            gradient,
            skew: (root - 1.0) / 2.0,
            unskew: (3.0 - root) / 6.0,
        }
    }

    /// `N` (1 or 2) independent noises at one point for the price of one hash.
    #[inline]
    fn simplex<const N: usize>(&self, x: f64, y: f64, key: u64) -> [f64; N] {
        let skew = (x + y) * self.skew;
        let (i, j) = ((x + skew).floor(), (y + skew).floor());
        let unskew = (i + j) * self.unskew;
        let (x0, y0) = (x - (i - unskew), y - (j - unskew));
        let step_x = x0 > y0;
        let (sx, sy) = if step_x { (1.0, 0.0) } else { (0.0, 1.0) };
        let base = (i as i64 as u64)
            .wrapping_mul(KX)
            .wrapping_add((j as i64 as u64).wrapping_mul(KY));
        let corners = [
            (base, x0, y0),
            (
                base.wrapping_add(if step_x { KX } else { KY }),
                x0 - sx + self.unskew,
                y0 - sy + self.unskew,
            ),
            (
                base.wrapping_add(KX).wrapping_add(KY),
                x0 - 1.0 + 2.0 * self.unskew,
                y0 - 1.0 + 2.0 * self.unskew,
            ),
        ];
        let mut total = [0.0; N];
        for (hash, dx, dy) in corners {
            let mut falloff = (0.5 - (dx * dx + dy * dy)).max(0.0);
            falloff *= falloff;
            falloff *= falloff;
            let mut h = hash.wrapping_add(key);
            h ^= h >> 32;
            h = h.wrapping_mul(M1);
            h ^= h >> 29;
            h = h.wrapping_mul(M2);
            for (n, sum) in total.iter_mut().enumerate() {
                let g = self.gradient[(h >> (56 - 8 * n)) as usize & 255];
                *sum += (g[0] * dx + g[1] * dy) * falloff;
            }
        }
        total.map(|t| t * 70.0)
    }
}

struct Octave {
    key: u64,
    cos: f64,
    sin: f64,
    shift: [f64; 2],
    amplitude: f64,
}

/// A fractal sum of octaves with everything that depends only on the seed worked out.
pub struct Fractal(Vec<Octave>);

impl Fractal {
    pub fn new(seed: u64, scales_m: &[f64], amplitudes: &[f64]) -> Self {
        let unit = |s: u64| s as f64 / 2.0_f64.powi(64);
        let octave = |(n, (&scale, &amplitude)): (usize, (&f64, &f64))| {
            let own = derive_seed(seed, 100 + n as u64);
            let turn = unit(derive_seed(own, 1)) * 2.0 * std::f64::consts::PI;
            let angle = 2.399963229728653 * n as f64 + turn;
            Octave {
                key: derive_seed(own, 0),
                cos: angle.cos() / scale,
                sin: angle.sin() / scale,
                shift: [2, 3].map(|k| unit(derive_seed(own, k)) * 289.0),
                amplitude,
            }
        };
        let octaves = scales_m.iter().zip(amplitudes).enumerate();
        Self(octaves.map(octave).collect())
    }

    #[inline]
    pub fn at<const N: usize>(&self, lattice: &Lattice, p: [f64; 2]) -> [f64; N] {
        let mut total = [0.0; N];
        for o in &self.0 {
            let u = p[0] * o.cos - p[1] * o.sin + o.shift[0];
            let v = p[0] * o.sin + p[1] * o.cos + o.shift[1];
            let value = lattice.simplex::<N>(u, v, o.key);
            for (t, v) in total.iter_mut().zip(value) {
                *t += o.amplitude * v;
            }
        }
        total
    }
}

/// Fractal noise mapped to a value uniform on [0, 1] by a table of its distribution.
pub struct Uniform {
    pub noise: Fractal,
    pub low: f64,
    pub step: f64,
    pub levels: Vec<f64>,
}

impl Uniform {
    #[inline]
    pub fn at(&self, lattice: &Lattice, p: [f64; 2]) -> f64 {
        let [value] = self.noise.at::<1>(lattice, p);
        let top = self.levels.len() as f64 - 1.000001;
        let at = ((value - self.low) / self.step).clamp(0.0, top);
        let below = at as usize;
        let lower = self.levels[below];
        (at - below as f64) * (self.levels[below + 1] - lower) + lower
    }
}

/// Domain warping by several warps in turn: `(amplitude in metres, noise)`.
pub struct Warps(pub Vec<(f64, Fractal)>);

impl Warps {
    #[inline]
    pub fn apply(&self, lattice: &Lattice, mut p: [f64; 2]) -> [f64; 2] {
        for (amplitude_m, noise) in &self.0 {
            let [dx, dy] = noise.at::<2>(lattice, p);
            p = [p[0] + amplitude_m * dx, p[1] + amplitude_m * dy];
        }
        p
    }
}

fn polynomial(c: &[f64], x: f64) -> f64 {
    c.iter().rev().fold(0.0, |sum, c| sum * x + c)
}

const A: [f64; 8] = [
    3.387_132_872_796_366_5,
    1.331_416_678_917_843_8e2,
    1.971_590_950_306_551_3e3,
    1.373_169_376_550_946e4,
    4.592_195_393_154_987e4,
    6.726_577_092_700_87e4,
    3.343_057_558_358_813e4,
    2.509_080_928_730_122_7e3,
];
const B: [f64; 8] = [
    1.0,
    4.231_333_070_160_091e1,
    6.871_870_074_920_579e2,
    5.394_196_021_424_751e3,
    2.121_379_430_158_659_7e4,
    3.930_789_580_009_271e4,
    2.872_908_573_572_194_3e4,
    5.226_495_278_852_854e3,
];
const C: [f64; 8] = [
    1.423_437_110_749_683_5,
    4.630_337_846_156_546,
    5.769_497_221_460_691,
    3.647_848_324_763_204_5,
    1.270_458_252_452_368_4,
    2.417_807_251_774_506e-1,
    2.272_384_498_926_918_4e-2,
    7.745_450_142_783_414e-4,
];
const D: [f64; 8] = [
    1.0,
    2.053_191_626_637_759,
    1.676_384_830_183_803_8,
    6.897_673_349_851e-1,
    1.481_039_764_274_800_8e-1,
    1.519_866_656_361_645_7e-2,
    5.475_938_084_995_345e-4,
    1.050_750_071_644_416_9e-9,
];

/// Quantile of the standard normal distribution for `p` from 1e-6 to 1 - 1e-6 (Wichura,
/// algorithm AS 241, Applied Statistics 37, 1988; its tail beyond 1e-11 is left out).
pub fn normal_quantile(p: f64) -> f64 {
    let q = p - 0.5;
    if q.abs() <= 0.425 {
        let r = 0.180625 - q * q;
        return q * polynomial(&A, r) / polynomial(&B, r);
    }
    let tail = if q < 0.0 { p } else { 1.0 - p };
    let r = (-tail.ln()).sqrt() - 1.6;
    (polynomial(&C, r) / polynomial(&D, r)).copysign(q)
}
