//! Random numbers that belong to a camera sample (`orss.render.streams`, and "Random numbers
//! and nets" of docs/science/physics/rendering.md). All integer arithmetic wraps.

/// 2^64 over the golden ratio: the increment of SplitMix64.
pub const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;
/// Dimensions of a bounce in the counter.
pub const DIMENSIONS: u64 = 64;
/// Bounces of a replicate in the counter.
pub const MAX_BOUNCES: u64 = 1024;

/// The first dimension of each purpose.
pub mod purpose {
    pub const JITTER: u64 = 0;
    pub const PICK: u64 = 2;
    pub const SKY: u64 = 3;
    pub const MIXTURE: u64 = 5;
    pub const BSDF: u64 = 6;
    pub const ROULETTE: u64 = 13;
}

/// SplitMix64's output function.
#[inline]
pub fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// The stream of sample `sample` of the image's pixel `pixel` under the run's key.
#[inline]
pub fn sample_stream(key: u64, pixel: u64, sample: u64) -> u64 {
    let of_pixel = mix(key ^ mix(pixel.wrapping_add(GOLDEN)));
    mix(of_pixel.wrapping_add(GOLDEN.wrapping_mul(sample.wrapping_add(1))))
}

/// The stream of replicate `replicate` of a split camera sample (0: the sample's own).
#[inline]
pub fn replicate_stream(stream: u64, replicate: u64) -> u64 {
    let step = replicate.wrapping_mul(DIMENSIONS * MAX_BOUNCES);
    stream.wrapping_add(GOLDEN.wrapping_mul(step))
}

/// A 24-bit number in [0, 1), exact in `f32`.
#[inline]
pub fn unit(bits: u32) -> f32 {
    bits as f32 * (1.0 / 16_777_216.0)
}

/// The number of dimension `dimension` (counted from the purpose) of a bounce.
#[inline]
pub fn uniform(stream: u64, bounce: u64, dimension: u64) -> f32 {
    let counter = 1u64
        .wrapping_add(dimension)
        .wrapping_add(DIMENSIONS.wrapping_mul(bounce));
    let bits = mix(stream.wrapping_add(GOLDEN.wrapping_mul(counter)));
    unit((bits >> 40) as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitmix_first_output() {
        // The first output of SplitMix64 seeded with 0 (Vigna's reference code).
        assert_eq!(mix(GOLDEN), 0xE220_A839_7B1D_CDAF);
    }
}
