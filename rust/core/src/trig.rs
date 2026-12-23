//! `sin` and `cos` of `f32` as NumPy computes them for arrays.
//!
//! This follows the routine of NumPy's `loops_trigonometric.dispatch.cpp` (its constants and
//! the order of its steps: a Cody-Waite reduction by pi/2 and polynomials, with fused
//! multiply-adds; NumPy credits the sine polynomial to unpublished work by T. Myklebust).
//! Copyright (c) 2005-2025, NumPy Developers, BSD 3-Clause: see
//! `rust/python/THIRD-PARTY-NOTICES.md`.
//!
//! NumPy does not use the system's `sinf` and `cosf` there, which differ from it in the last
//! bit in about one value in eight; near a grazing angle that difference shows in a path's
//! weight. Checked against NumPy by `tests/render/test_rust_loop.py`, for angles of a few
//! turns, which is all the tracer asks for. Where NumPy takes another path (x86 processors
//! without fused multiply-add), the two tracers still agree within their stated tolerances.

const TWO_OVER_PI: u32 = 0x3F22_F983; // 0x1.45f306p-1
const PIO2_HIGH: u32 = 0xBFC9_0FD8; // -0x1.921fb0p+00
const PIO2_MEDIUM: u32 = 0xB4A8_885A; // -0x1.5110b4p-22
const PIO2_LOW: u32 = 0xA7C2_34C4; // -0x1.846988p-48
const SIN9: u32 = 0x363E_9DDE; // 0x1.7d3bbcp-19
const SIN7: u32 = 0xB950_35DD; // -0x1.a06bbap-13
const SIN5: u32 = 0x3C08_88CD; // 0x1.11119ap-07
const SIN3: u32 = 0xBE2A_AAAB; // -0x1.555556p-03
const COS8: u32 = 0x37CC_730B; // 0x1.98e616p-16
const COS6: u32 = 0xBAB6_036E; // -0x1.6c06dcp-10
const COS4: u32 = 0x3D2A_AA9E; // 0x1.55553cp-05
const COS2: u32 = 0xBF00_0000; // -0x1.000000p-01

/// Sine of `x + quarter_turns * pi/2`, for `|x|` below about 1e4.
#[inline]
fn of(x: f32, quarter_turns: i32) -> f32 {
    let c = f32::from_bits;
    let quadrant = (x * c(TWO_OVER_PI)).round_ties_even();
    let r = quadrant.mul_add(c(PIO2_HIGH), x);
    let r = quadrant.mul_add(c(PIO2_MEDIUM), r);
    let r = quadrant.mul_add(c(PIO2_LOW), r);
    let r2 = r * r;
    let turns = (quadrant as i32).wrapping_add(quarter_turns);
    let value = if turns & 1 == 0 {
        let p = c(SIN9).mul_add(r2, c(SIN7));
        let p = p.mul_add(r2, c(SIN5));
        let p = p.mul_add(r2, c(SIN3));
        (p * r2).mul_add(r, r)
    } else {
        let p = c(COS8).mul_add(r2, c(COS6));
        let p = p.mul_add(r2, c(COS4));
        let p = p.mul_add(r2, c(COS2));
        p.mul_add(r2, 1.0)
    };
    if turns & 2 == 0 { value } else { -value }
}

#[inline]
pub fn sin(x: f32) -> f32 {
    of(x, 0)
}

#[inline]
pub fn cos(x: f32) -> f32 {
    of(x, 1)
}

#[cfg(test)]
mod tests {
    #[test]
    fn close_to_the_system_functions() {
        for i in -2000..2000 {
            let x = i as f32 * 0.005;
            assert!((super::sin(x) - x.sin()).abs() <= 2.0 * f32::EPSILON);
            assert!((super::cos(x) - x.cos()).abs() <= 2.0 * f32::EPSILON);
        }
    }
}
