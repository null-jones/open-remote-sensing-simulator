//! The material weights of the lawn's ground at given points.
//!
//!     ground SPEC POINTS OUT THREADS REPEATS
//!
//! SPEC is the text `ground_compare.py` writes, POINTS are little-endian float64 pairs, OUT
//! gets one row of weights a point. Prints the least wall time of a repeat, nanoseconds a point.

mod fields;
mod noise;
mod spec;

use std::{env, error::Error, fs, time::Instant};

use fields::{Field, Point};
use noise::{Lattice, Uniform, normal_quantile};

pub type Result<T> = std::result::Result<T, Box<dyn Error>>;

const ROWS: usize = 16;
const MAX_SHARES: usize = 8;

struct Blend {
    noises: Vec<Uniform>,
    offsets: Vec<f64>,
    sharpness: f64,
}

struct Paint {
    rows: Vec<usize>,
    blend: Option<Blend>,
    split: Vec<Option<Uniform>>,
}

pub struct Ground {
    lattice: Lattice,
    fields: Vec<Field>,
    paints: Vec<Paint>,
}

impl Blend {
    fn shares(&self, lattice: &Lattice, p: Point) -> [f64; MAX_SHARES] {
        let mut out = [0.0; MAX_SHARES];
        let mut most = f64::NEG_INFINITY;
        for ((z, noise), offset) in out.iter_mut().zip(&self.noises).zip(&self.offsets) {
            let u = noise.at(lattice, p).clamp(1e-6, 1.0 - 1e-6);
            *z = self.sharpness * normal_quantile(u) + offset;
            most = most.max(*z);
        }
        let used = &mut out[..self.noises.len()];
        used.iter_mut().for_each(|z| *z = (*z - most).exp());
        let sum: f64 = used.iter().sum();
        used.iter_mut().for_each(|z| *z /= sum);
        out
    }
}

impl Ground {
    /// From the top layer down, and no further than where one hides all below it.
    fn weights(&self, p: Point, out: &mut [f64]) {
        out.fill(0.0);
        let mut left = 1.0;
        for (field, paint) in self.fields.iter().zip(&self.paints[1..]).rev() {
            let cover = field.at(&self.lattice, p);
            self.fill(paint, p, cover * left, out);
            left *= 1.0 - cover;
            if cover >= 1.0 {
                return;
            }
        }
        self.fill(&self.paints[0], p, left, out);
    }

    fn fill(&self, paint: &Paint, p: Point, cover: f64, out: &mut [f64]) {
        if cover == 0.0 {
            return;
        }
        let shares = match &paint.blend {
            Some(blend) => blend.shares(&self.lattice, p),
            None => [1.0; MAX_SHARES],
        };
        let mut rows = paint.rows.iter();
        let mut add = |value: f64| {
            if let Some(&row) = rows.next() {
                out[row] += value;
            }
        };
        for (split, share) in paint.split.iter().zip(shares) {
            let part = cover * share;
            if let Some(noise) = split {
                let lighter = noise.at(&self.lattice, p);
                add(part * (1.0 - lighter));
                add(part * lighter);
            } else {
                add(part);
            }
        }
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    let [spec, points, out, threads, repeats] = &args[..] else {
        return Err("usage: ground SPEC POINTS OUT THREADS REPEATS".into());
    };
    let ground = spec::read(&fs::read_to_string(spec)?)?;
    let numbers: Vec<f64> = fs::read(points)?
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| f64::from_le_bytes(*b))
        .collect();
    let points = numbers.as_chunks::<2>().0;
    let threads: usize = threads.parse()?;
    let mut weights = vec![0.0; ROWS * points.len()];
    let share = points.len().div_ceil(threads).max(1);
    let mut least = f64::INFINITY;
    for _ in 0..repeats.parse::<usize>()? {
        let start = Instant::now();
        std::thread::scope(|scope| {
            for (some, out) in points.chunks(share).zip(weights.chunks_mut(share * ROWS)) {
                let ground = &ground;
                scope.spawn(move || {
                    for (&p, row) in some.iter().zip(out.as_chunks_mut::<ROWS>().0) {
                        ground.weights(p, row);
                    }
                });
            }
        });
        least = least.min(start.elapsed().as_secs_f64());
    }
    let bytes: Vec<u8> = weights.iter().flat_map(|w| w.to_le_bytes()).collect();
    fs::write(out, bytes)?;
    println!("{:.1}", 1e9 * least / points.len() as f64);
    Ok(())
}
