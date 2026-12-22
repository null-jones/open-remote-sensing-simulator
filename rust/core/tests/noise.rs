//! The core on its own: what it refuses and what holds whatever the numbers are. That it gives
//! the values of the Python noise is tested from Python (tests/test_rust_core.py).

use orss_kernel::Error;
use orss_kernel::noise::{self, Fractal, Levels, Octave};

fn gradients() -> (Vec<f64>, Vec<f64>) {
    let angle = |k: usize| (k as f64 + 0.5) * std::f64::consts::TAU / 256.0;
    (
        (0..256).map(|k| angle(k).cos()).collect(),
        (0..256).map(|k| angle(k).sin()).collect(),
    )
}

const OCTAVES: [Octave; 2] = [
    Octave {
        key: 1,
        cos_per_m: 0.3,
        sin_per_m: 0.1,
        shift: [17.0, 201.0],
        amplitude: 0.8,
    },
    Octave {
        key: u64::MAX,
        cos_per_m: -2.0,
        sin_per_m: 1.5,
        shift: [3.0, 4.0],
        amplitude: 0.6,
    },
];

fn points(n: usize) -> Vec<f64> {
    (0..2 * n)
        .map(|k| (k as f64 * 0.7719).sin() * 500.0)
        .collect()
}

#[test]
fn a_point_does_not_depend_on_its_neighbours() {
    let (gx, gy) = gradients();
    let noise = Fractal::new(&gx, &gy, &OCTAVES).unwrap();
    let points = points(1000);
    let mut whole = vec![0.0; 1000];
    noise::fractal(&noise, &points, &mut whole).unwrap();
    for (k, p) in points.chunks(2).enumerate() {
        let mut one = [0.0];
        noise::fractal(&noise, p, &mut one).unwrap();
        assert_eq!(one[0].to_bits(), whole[k].to_bits());
    }
    // A unit gradient noise, so the sum of the amplitudes bounds it with room to spare.
    assert!(whole.iter().all(|v| v.abs() < 2.0));
    assert!(whole.iter().any(|v| v.abs() > 0.1));
}

#[test]
fn uniform_stays_in_the_range_of_the_levels() {
    let (gx, gy) = gradients();
    let noise = Fractal::new(&gx, &gy, &OCTAVES).unwrap();
    let table = [0.0, 0.5, 1.0];
    let levels = Levels::new(-0.1, 0.1, &table).unwrap();
    let mut out = vec![-1.0; 1000];
    noise::uniform(&noise, &levels, &points(1000), &mut out).unwrap();
    assert!(out.iter().all(|u| (0.0..=1.0).contains(u)));
}

#[test]
fn a_warp_of_amplitude_zero_moves_nothing() {
    let (gx, gy) = gradients();
    let noise = Fractal::new(&gx, &gy, &OCTAVES).unwrap();
    let points = points(100);
    let mut out = vec![0.0; 200];
    noise::warp(&noise, 0.0, &points, &mut out).unwrap();
    assert_eq!(out, points);
}

#[test]
fn hostile_input_is_an_error_and_not_a_panic() {
    let (gx, gy) = gradients();
    let noise = Fractal::new(&gx, &gy, &OCTAVES).unwrap();
    let mut one = [0.0];
    for bad in [f64::NAN, f64::INFINITY, -f64::INFINITY, 1.1e8] {
        let refused = noise::fractal(&noise, &[0.0, bad], &mut one);
        assert_eq!(refused, Err(Error::Point));
    }
    assert_eq!(
        noise::fractal(&noise, &[0.0], &mut one),
        Err(Error::Length("points_m"))
    );
    assert_eq!(
        noise::fractal(&noise, &[0.0; 4], &mut one),
        Err(Error::Length("out"))
    );
    assert_eq!(
        Fractal::new(&gx[1..], &gy, &OCTAVES).err(),
        Some(Error::Length("gradients"))
    );
    assert_eq!(
        Levels::new(0.0, 1.0, &[0.0]).err(),
        Some(Error::Length("levels"))
    );
    assert_eq!(
        Levels::new(0.0, 0.0, &[0.0, 1.0]).err(),
        Some(Error::Number("step"))
    );
    assert_eq!(
        noise::warp(&noise, f64::NAN, &[0.0, 0.0], &mut [0.0; 2]),
        Err(Error::Number("amplitude_m"))
    );
}

#[test]
fn a_lattice_beyond_the_integers_does_not_panic() {
    let (gx, gy) = gradients();
    let tiny = [Octave {
        cos_per_m: 1.0e300,
        ..OCTAVES[0]
    }];
    let noise = Fractal::new(&gx, &gy, &tiny).unwrap();
    let mut one = [0.0];
    noise::fractal(&noise, &[1.0e8, -1.0e8], &mut one).unwrap();
}
