//! The scrambled two-dimensional nets of a pixel (`orss.render.sampling`): the first two Sobol
//! dimensions with a hashed Owen scramble (Burley, JCGT 9(4), 2020) and, for each pixel, its own
//! order of the points.

use crate::Error;
use crate::stream::{GOLDEN, mix, sample_stream, unit};

/// The sample numbers from which the nets take their streams: above any run's samples.
const NET_STREAM: u64 = 1 << 32;
/// ... and from which the links between them take theirs.
const LINK_STREAM: u64 = 1 << 33;
/// Most points of one net: the order is held in two bytes.
pub const MAX_POINTS: usize = 1 << 16;

/// The first `count` points of the two Sobol dimensions, as 32-bit fractions.
pub struct Sobol {
    first: Vec<u32>,
    second: Vec<u32>,
}

impl Sobol {
    pub fn new(count: usize) -> Self {
        let mut first = vec![0u32; count];
        let mut second = vec![0u32; count];
        for index in 0..count {
            let (mut one, mut two) = (1u32 << 31, 1u32 << 31);
            for bit in 0..32 {
                if (index as u64 >> bit) & 1 == 1 {
                    first[index] ^= one;
                    second[index] ^= two;
                }
                one >>= 1;
                two ^= two >> 1;
            }
        }
        Self { first, second }
    }
}

/// Nested uniform scramble of a 32-bit fraction by the Laine-Karras hash.
#[inline]
pub fn owen_scramble(x: u32, seed: u32) -> u32 {
    let mut y = x.reverse_bits().wrapping_add(seed);
    for constant in [0x6C50_B47Cu32, 0xB82F_1E52, 0xC7AF_E638, 0x8D22_F6E6] {
        y ^= y.wrapping_mul(constant);
    }
    y.reverse_bits()
}

/// Sorts `keyed` (random key, column) and leaves the columns, ties by column.
fn shuffle(keyed: &mut [u64]) {
    for (column, key) in keyed.iter_mut().enumerate() {
        *key = (*key & !0xFFFF) | column as u64;
    }
    keyed.sort_unstable();
    for key in keyed {
        *key &= 0xFFFF;
    }
}

/// One independently scrambled and shuffled net for each pixel of a list.
pub struct Net {
    size: usize,
    scramble: Vec<[u32; 2]>,
    order: Vec<u16>,
}

impl Net {
    /// Bytes reserved.
    pub fn bytes(&self) -> usize {
        self.order.capacity() * 2 + self.scramble.capacity() * 8
    }

    /// The nets number `net` of the pixels numbered `pixels` in the image, for at least
    /// `samples` points each.
    pub fn new(key: u64, pixels: &[u64], samples: usize, net: u64) -> Result<Self, Error> {
        if samples > MAX_POINTS {
            return Err(Error::Limit("samples_per_pixel"));
        }
        let size = samples.max(1).next_power_of_two();
        let count = pixels
            .len()
            .checked_mul(size)
            .ok_or(Error::Limit("pixels"))?;
        let mut order = Vec::new();
        order
            .try_reserve_exact(count)
            .map_err(|_| Error::Limit("memory"))?;
        let mut scramble = Vec::new();
        scramble
            .try_reserve_exact(pixels.len())
            .map_err(|_| Error::Limit("memory"))?;
        let mut ranked = vec![0u64; size];
        for &pixel in pixels {
            let base = sample_stream(key, pixel, NET_STREAM + net);
            let seeds = mix(base.wrapping_add(GOLDEN));
            scramble.push([seeds as u32, (seeds >> 32) as u32]);
            for (i, value) in ranked.iter_mut().enumerate() {
                *value = mix(base.wrapping_add(GOLDEN.wrapping_mul(i as u64 + 2)));
            }
            shuffle(&mut ranked);
            order.extend(ranked.iter().map(|&column| column as u16));
        }
        Ok(Self {
            size,
            scramble,
            order,
        })
    }

    /// Points of each net (a power of two).
    pub fn size(&self) -> usize {
        self.size
    }

    /// The index in the Sobol sequence of sample `sample` of the pixel.
    #[inline]
    pub fn index(&self, pixel: usize, sample: usize) -> usize {
        self.order[pixel * self.size + sample] as usize
    }

    #[inline]
    fn scrambled(&self, pixel: usize, index: usize, sobol: &Sobol) -> [f32; 2] {
        let [a, b] = self.scramble[pixel];
        [
            unit(owen_scramble(sobol.first[index], a) >> 8),
            unit(owen_scramble(sobol.second[index], b) >> 8),
        ]
    }

    /// The point of sample `sample` of the pixel; `sobol` holds at least [`Net::size`] points.
    #[inline]
    pub fn point(&self, pixel: usize, sample: usize, sobol: &Sobol) -> [f32; 2] {
        self.scrambled(pixel, self.index(pixel, sample), sobol)
    }

    /// The point of replicate `replicate` of a split sample: number `replicate * size + order`
    /// of the same scrambled sequence, which `sobol` holds up to the replicates asked for.
    #[inline]
    pub fn nested_point(
        &self,
        pixel: usize,
        sample: usize,
        replicate: usize,
        sobol: &Sobol,
    ) -> [f32; 2] {
        let index = replicate * self.size + self.index(pixel, sample);
        self.scrambled(pixel, index, sobol)
    }
}

/// Makes every aligned block of `size / blocks` points of `position` a block of each of the
/// `others` (given with their net numbers) too, by reordering them.
pub fn link_blocks(
    key: u64,
    pixels: &[u64],
    position: &Net,
    others: &mut [(u64, &mut Net)],
    blocks: usize,
) -> Result<(), Error> {
    let size = position.size;
    if blocks == 0 || !size.is_multiple_of(blocks) {
        return Err(Error::Limit("blocks"));
    }
    let each = size / blocks;
    let mut samples = vec![0u64; size];
    let mut permutation = vec![0u64; blocks];
    for (net, other) in others.iter_mut() {
        if other.size != size || other.scramble.len() != pixels.len() {
            return Err(Error::Length("others"));
        }
        for (p, &pixel) in pixels.iter().enumerate() {
            let base = sample_stream(key, pixel, LINK_STREAM + *net);
            for (i, value) in samples.iter_mut().enumerate() {
                let block = (position.index(p, i) / each) as u64;
                let random = mix(base.wrapping_add(GOLDEN.wrapping_mul(i as u64 + 2)));
                *value = (block << 62) | (random >> 2);
            }
            shuffle(&mut samples);
            for (k, value) in permutation.iter_mut().enumerate() {
                let step = (size + 2 + k) as u64;
                *value = mix(base.wrapping_add(GOLDEN.wrapping_mul(step)));
            }
            shuffle(&mut permutation);
            for (rank, &sample) in samples.iter().enumerate() {
                let point = permutation[rank / each] as usize * each + rank % each;
                other.order[p * size + sample as usize] = point as u16;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_net_has_one_point_in_each_elementary_interval() {
        let sobol = Sobol::new(16);
        let net = Net::new(7, &[3], 16, 0).unwrap();
        for bits in 0..=4 {
            let mut seen = [false; 16];
            for sample in 0..16 {
                let [x, y] = net.point(0, sample, &sobol);
                let column = (x * (1u32 << bits) as f32) as usize;
                let row = (y * (16u32 >> bits) as f32) as usize;
                let cell = row * (1 << bits) + column;
                assert!(!seen[cell]);
                seen[cell] = true;
            }
        }
    }
}
