//! The coverage fields the lawn uses, one point at a time.

use crate::noise::{Lattice, Uniform, Warps};

pub type Point = [f64; 2];

fn smoothstep(x: f64) -> f64 {
    let t = x.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn ramp_below(distance: f64, edge: f64, softness: f64) -> f64 {
    if softness <= 0.0 {
        return f64::from(distance <= edge);
    }
    1.0 - smoothstep((distance - edge) / softness + 0.5)
}

fn band(distance: f64, distance_m: f64, fade_m: f64) -> f64 {
    if fade_m <= 0.0 {
        return f64::from(distance <= distance_m);
    }
    1.0 - smoothstep(((distance - (distance_m - fade_m)) / fade_m).min(1.0))
}

/// Shapes by their boxes `[xmin, ymin, xmax, ymax]` in the cells of a grid.
pub struct Grid {
    cell_m: f64,
    first: [i64; 2],
    shape: [i64; 2],
    starts: Vec<u32>,
    items: Vec<u32>,
}

impl Grid {
    pub fn new(boxes_m: &[[f64; 4]]) -> Self {
        let mut extents: Vec<f64> = boxes_m
            .iter()
            .map(|b| (b[2] - b[0]).max(b[3] - b[1]))
            .collect();
        extents.sort_by(f64::total_cmp);
        let median = extents.get(extents.len() / 2).copied().unwrap_or(1.0);
        let cell_m = (median / 3.0).max(0.05);
        let spans: Vec<[i64; 4]> = boxes_m
            .iter()
            .map(|b| b.map(|x| (x / cell_m).floor() as i64))
            .collect();
        let edge = |k: usize, pick: fn(i64, i64) -> i64| {
            spans.iter().map(|s| s[k]).reduce(pick).unwrap_or(0)
        };
        let first = [edge(0, i64::min), edge(1, i64::min)];
        let shape = [
            edge(2, i64::max) - first[0] + 1,
            edge(3, i64::max) - first[1] + 1,
        ];
        let mut cells = vec![Vec::new(); (shape[0] * shape[1]) as usize];
        for (item, s) in spans.iter().enumerate() {
            for ix in s[0]..=s[2] {
                for iy in s[1]..=s[3] {
                    let at = (ix - first[0]) * shape[1] + iy - first[1];
                    cells[at as usize].push(item as u32);
                }
            }
        }
        let mut starts = vec![0];
        let mut items = Vec::new();
        for cell in cells {
            items.extend(cell);
            starts.push(items.len() as u32);
        }
        Self {
            cell_m,
            first,
            shape,
            starts,
            items,
        }
    }

    #[inline]
    fn near(&self, p: Point) -> &[u32] {
        let x = (p[0] / self.cell_m).floor() as i64 - self.first[0];
        let y = (p[1] / self.cell_m).floor() as i64 - self.first[1];
        if x < 0 || y < 0 || x >= self.shape[0] || y >= self.shape[1] {
            return &[];
        }
        let at = (x * self.shape[1] + y) as usize;
        &self.items[self.starts[at] as usize..self.starts[at + 1] as usize]
    }
}

/// Distance to the nearest segment, infinite beyond `max_m`.
pub struct Lines {
    segments: Vec<[f64; 4]>,
    grid: Grid,
    max_m: f64,
}

impl Lines {
    pub fn new(segments: Vec<[f64; 4]>, max_m: f64) -> Self {
        let boxes: Vec<[f64; 4]> = segments
            .iter()
            .map(|&[ax, ay, bx, by]| {
                [
                    ax.min(bx) - max_m,
                    ay.min(by) - max_m,
                    ax.max(bx) + max_m,
                    ay.max(by) + max_m,
                ]
            })
            .collect();
        Self {
            segments,
            grid: Grid::new(&boxes),
            max_m,
        }
    }

    #[inline]
    fn distance(&self, p: Point) -> f64 {
        let mut nearest = f64::INFINITY;
        for &i in self.grid.near(p) {
            let [ax, ay, bx, by] = self.segments[i as usize];
            let (dx, dy, rx, ry) = (bx - ax, by - ay, p[0] - ax, p[1] - ay);
            let t = ((rx * dx + ry * dy) / (dx * dx + dy * dy).max(1e-30)).clamp(0.0, 1.0);
            nearest = nearest.min((rx - t * dx).hypot(ry - t * dy));
        }
        if nearest > self.max_m {
            f64::INFINITY
        } else {
            nearest
        }
    }
}

/// What multiplies a noise cover's coverage.
pub enum Amount {
    Everywhere,
    /// Rows `x, y, cos, sin, half length, half width`; then distance and fade in metres.
    Footprints(Vec<[f64; 6]>, f64, f64),
    /// Lines and the fade in metres.
    Lines(Lines, f64),
}

impl Amount {
    #[inline]
    fn at(&self, p: Point) -> f64 {
        match self {
            Self::Everywhere => 1.0,
            Self::Footprints(rows, distance_m, fade_m) => rows
                .iter()
                .map(|&[x, y, cos, sin, length, width]| {
                    let (dx, dy) = (p[0] - x, p[1] - y);
                    let along = ((dx * cos + dy * sin).abs() - length).max(0.0);
                    let across = ((dy * cos - dx * sin).abs() - width).max(0.0);
                    band(along.hypot(across), *distance_m, *fade_m)
                })
                .fold(0.0, f64::max),
            Self::Lines(lines, fade_m) => band(lines.distance(p), lines.max_m, *fade_m),
        }
    }
}

pub struct NoiseCover {
    pub coverage: f64,
    pub softness: f64,
    pub noise: Uniform,
    pub warps: Warps,
    pub amount: Amount,
}

pub struct Paths {
    pub lines: Lines,
    pub warps: Warps,
    pub width_m: f64,
    pub softness_m: f64,
    pub strength: f64,
    pub patchiness: f64,
    pub patches: Uniform,
}

pub struct Disc {
    pub centre: Point,
    pub radius_m: f64,
    pub strength: f64,
    pub amplitudes: [f64; 4],
    pub phases: [f64; 4],
}

pub struct Spots {
    pub discs: Vec<Disc>,
    pub grid: Grid,
    pub warps: Warps,
    pub softness: f64,
    pub core: f64,
}

/// Unworn paint: rows `ax, ay, bx, by, half width`.
pub struct Bars {
    pub bars: Vec<[f64; 5]>,
    pub grid: Grid,
}

pub enum Field {
    Noise(NoiseCover),
    Paths(Paths),
    Spots(Spots),
    Bars(Bars),
}

impl NoiseCover {
    fn at(&self, lattice: &Lattice, p: Point) -> f64 {
        let local = self.coverage * self.amount.at(p);
        if local <= 0.0 {
            return 0.0;
        }
        if local >= 1.0 {
            return 1.0;
        }
        let u = self.noise.at(lattice, self.warps.apply(lattice, p));
        let width = self.softness.min(2.0 * local.min(1.0 - local));
        if width > 1e-9 {
            smoothstep((u - (1.0 - local)) / width + 0.5)
        } else {
            f64::from(u > 1.0 - local)
        }
    }
}

impl Paths {
    fn at(&self, lattice: &Lattice, p: Point) -> f64 {
        if self.lines.distance(p).is_infinite() {
            return 0.0;
        }
        let d = self.lines.distance(self.warps.apply(lattice, p));
        if d.is_infinite() {
            return 0.0;
        }
        let cover = self.strength * ramp_below(d, self.width_m / 2.0, self.softness_m);
        if cover <= 0.0 || self.patchiness <= 0.0 {
            return cover;
        }
        cover * (1.0 - self.patchiness * self.patches.at(lattice, p))
    }
}

impl Spots {
    fn at(&self, lattice: &Lattice, p: Point) -> f64 {
        const ORDERS: [f64; 4] = [2.0, 3.0, 5.0, 9.0];
        let near = self.grid.near(p);
        if near.is_empty() {
            return 0.0;
        }
        let q = self.warps.apply(lattice, p);
        let mut cover = 0.0_f64;
        for &i in near {
            let disc = &self.discs[i as usize];
            let (x, y) = (q[0] - disc.centre[0], q[1] - disc.centre[1]);
            let angle = y.atan2(x);
            let mut bumps = 1.0;
            for (k, order) in ORDERS.iter().enumerate() {
                bumps += disc.amplitudes[k] * (order * angle + disc.phases[k]).cos();
            }
            let r = x.hypot(y) / (disc.radius_m * bumps).max(1e-9);
            let inner = r.min(1.0);
            let value = disc.strength * ramp_below(r, 1.0, self.softness);
            cover = cover.max(value * (1.0 - self.core * (inner * inner)));
        }
        cover
    }
}

impl Bars {
    fn at(&self, p: Point) -> f64 {
        let hit = |&i: &u32| {
            let [ax, ay, bx, by, half] = self.bars[i as usize];
            let (dx, dy, rx, ry) = (bx - ax, by - ay, p[0] - ax, p[1] - ay);
            let length = dx.hypot(dy);
            let along = (rx * dx + ry * dy) / length;
            let across = (ry * dx - rx * dy).abs() / length;
            along >= 0.0 && along <= length && across <= half
        };
        f64::from(self.grid.near(p).iter().any(hit))
    }
}

impl Field {
    #[inline]
    pub fn at(&self, lattice: &Lattice, p: Point) -> f64 {
        match self {
            Self::Noise(field) => field.at(lattice, p),
            Self::Paths(field) => field.at(lattice, p),
            Self::Spots(field) => field.at(lattice, p),
            Self::Bars(field) => field.at(p),
        }
    }
}
