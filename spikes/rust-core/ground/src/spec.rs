//! Reads the numbers that `ground_compare.py` writes, in order, separated by white space.

use std::str::SplitWhitespace;

use crate::fields::{Amount, Bars, Disc, Field, Grid, Lines, NoiseCover, Paths, Spots};
use crate::noise::{Fractal, Lattice, Uniform, Warps};
use crate::{Blend, Ground, MAX_SHARES, Paint, ROWS, Result};

struct Words<'a>(SplitWhitespace<'a>);

impl<'a> Words<'a> {
    fn word(&mut self) -> Result<&'a str> {
        Ok(self.0.next().ok_or("the specification ends early")?)
    }

    fn f(&mut self) -> Result<f64> {
        Ok(self.word()?.parse()?)
    }

    fn n(&mut self) -> Result<usize> {
        Ok(self.word()?.parse()?)
    }

    fn array<const N: usize>(&mut self) -> Result<[f64; N]> {
        let mut out = [0.0; N];
        for x in &mut out {
            *x = self.f()?;
        }
        Ok(out)
    }

    /// A count, then so many items.
    fn list<T>(&mut self, mut one: impl FnMut(&mut Self) -> Result<T>) -> Result<Vec<T>> {
        let n = self.n()?;
        (0..n).map(|_| one(self)).collect()
    }

    fn fractal(&mut self) -> Result<Fractal> {
        let seed = self.word()?.parse()?;
        let octaves = self.list(Self::array::<2>)?;
        let (scales, amplitudes): (Vec<_>, Vec<_>) = octaves.iter().map(|o| (o[0], o[1])).unzip();
        Ok(Fractal::new(seed, &scales, &amplitudes))
    }

    fn uniform(&mut self) -> Result<Uniform> {
        Ok(Uniform {
            noise: self.fractal()?,
            low: self.f()?,
            step: self.f()?,
            levels: self.list(Self::f)?,
        })
    }

    fn warps(&mut self) -> Result<Warps> {
        Ok(Warps(self.list(|w| Ok((w.f()?, w.fractal()?)))?))
    }

    fn lines(&mut self) -> Result<Lines> {
        let max_m = self.f()?;
        Ok(Lines::new(self.list(Self::array::<4>)?, max_m))
    }

    fn amount(&mut self) -> Result<Amount> {
        Ok(match self.word()? {
            "everywhere" => Amount::Everywhere,
            "footprints" => {
                let [distance_m, fade_m] = self.array()?;
                Amount::Footprints(self.list(Self::array::<6>)?, distance_m, fade_m)
            }
            "lines" => {
                let fade_m = self.f()?;
                Amount::Lines(self.lines()?, fade_m)
            }
            other => return Err(format!("unknown amount {other}").into()),
        })
    }

    fn spots(&mut self) -> Result<Spots> {
        let [softness, core, reach] = self.array()?;
        let warps = self.warps()?;
        let discs = self.list(|w| {
            Ok(Disc {
                centre: w.array()?,
                radius_m: w.f()?,
                strength: w.f()?,
                amplitudes: w.array()?,
                phases: w.array()?,
            })
        })?;
        let boxes: Vec<_> = discs
            .iter()
            .map(|d| d.centre)
            .map(|[x, y]| [x - reach, y - reach, x + reach, y + reach])
            .collect();
        Ok(Spots {
            discs,
            grid: Grid::new(&boxes),
            warps,
            softness,
            core,
        })
    }

    fn bars(&mut self) -> Result<Bars> {
        let bars = self.list(Self::array::<5>)?;
        let boxes: Vec<_> = bars
            .iter()
            .map(|&[ax, ay, bx, by, half]| {
                [
                    ax.min(bx) - half,
                    ay.min(by) - half,
                    ax.max(bx) + half,
                    ay.max(by) + half,
                ]
            })
            .collect();
        Ok(Bars {
            bars,
            grid: Grid::new(&boxes),
        })
    }

    fn field(&mut self) -> Result<Field> {
        Ok(match self.word()? {
            "noise" => Field::Noise(NoiseCover {
                coverage: self.f()?,
                softness: self.f()?,
                noise: self.uniform()?,
                warps: self.warps()?,
                amount: self.amount()?,
            }),
            "paths" => Field::Paths(Paths {
                width_m: self.f()?,
                softness_m: self.f()?,
                strength: self.f()?,
                patchiness: self.f()?,
                lines: self.lines()?,
                warps: self.warps()?,
                patches: self.uniform()?,
            }),
            "spots" => Field::Spots(self.spots()?),
            "bars" => Field::Bars(self.bars()?),
            other => return Err(format!("unknown field {other}").into()),
        })
    }

    fn paint(&mut self) -> Result<Paint> {
        let rows = self.list(Self::n)?;
        let blend = match self.n()? {
            0 => None,
            _ => Some(Blend {
                noises: self.list(Self::uniform)?,
                offsets: self.list(Self::f)?,
                sharpness: self.f()?,
            }),
        };
        let split = self.list(|w| {
            Ok(match w.n()? {
                0 => None,
                _ => Some(w.uniform()?),
            })
        })?;
        if rows.iter().any(|&row| row >= ROWS) || split.len() > MAX_SHARES {
            return Err("a paint has more rows or shares than this program holds".into());
        }
        Ok(Paint { rows, blend, split })
    }
}

pub fn read(text: &str) -> Result<Ground> {
    let mut words = Words(text.split_whitespace());
    let mut gradient = [[0.0; 2]; 256];
    for g in &mut gradient {
        *g = words.array()?;
    }
    Ok(Ground {
        lattice: Lattice::new(gradient),
        fields: words.list(Words::field)?,
        paints: words.list(Words::paint)?,
    })
}
