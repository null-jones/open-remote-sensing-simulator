"""WP-1.6 / WP-1.6b: determinism and the full pipeline at 256 x 256 x 13 bands.

Memory: the streaming pipeline holds the output plus about three blocks of radiance whatever the
cube's size (measured per element in ``test_streaming.py``); the bound here is the old one
(200 MiB) for a 256 x 256 x 13 cube whose radiance is 256 x 256 x 431 float32.
Seeds: one root ``SeedSequence(160_301)`` spawned once into ``SEEDS`` (entries named below).
"""

from __future__ import annotations

import time
import tracemalloc

import numpy as np
from instrument_kit import sensor_spec

from orss.core import SpectralGrid
from orss.instrument import (
    band_set_from_spec,
    detect,
    detector_parameters_from_spec,
    make_dark_current_map,
    make_offset_map,
    make_prnu_map,
    signal_electrons,
    simulate_dn,
)

CENTRES = tuple(float(c) for c in np.linspace(450.0, 2250.0, 13))
GRID = SpectralGrid.regular(350.0, 2500.0, 5.0)
(
    S_SCENE,
    S_PRNU,
    S_OFFSET,
    S_FRAME,
    S_DRNU,
    S_EQ_CUBE,
    S_EQ_PRNU,
    S_EQ_DRNU,
    S_EQ_OFFSET,
    S_EQ_FRAME,
) = np.random.SeedSequence(160_301).spawn(10)


def build() -> tuple:
    spec = sensor_spec(centres_nm=CENTRES, fwhm_nm=40.0, bit_depth=12, integration_time_s=5e-3)
    return detector_parameters_from_spec(spec), band_set_from_spec(spec, GRID)


def test_full_pipeline_bounded_memory_time_and_determinism() -> None:
    params, bands = build()
    rng_scene = np.random.default_rng(S_SCENE)
    lam = GRID.wavelength_nm
    base = (0.02 + 0.08 * np.exp(-(((lam - 700.0) / 500.0) ** 2))).astype(np.float32)
    cube = (base * rng_scene.uniform(0.5, 1.5, (256, 256, 1)).astype(np.float32)).astype(np.float32)
    assert cube.shape == (256, 256, GRID.size)
    prnu = make_prnu_map((256, 256, 13), relative_std=0.01, seed=S_PRNU)
    offset = make_offset_map((256, 256, 13), std_electrons=2.0, seed=S_OFFSET)
    drnu = make_dark_current_map((256, 256, 13), relative_std=0.3, seed=S_DRNU)
    maps = {"prnu_gain": prnu, "dark_current_gain": drnu, "offset_electrons": offset}
    tracemalloc.start()
    start = time.perf_counter()
    result = simulate_dn(cube, GRID, bands, params, S_FRAME, **maps)
    elapsed = time.perf_counter() - start
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    dn = result.dn
    assert dn.shape == (256, 256, 13)
    assert dn.dtype == np.uint16
    assert result.valid.all()
    assert elapsed < 20.0
    # Peak: output (DN + mask: 3 bytes x 8.5e5) + about 3 radiance blocks (3 x 32 MiB of float64,
    # the cube is 56 MiB so one block covers it) as documented; assert a bound with margin.
    assert peak < 200 * 2**20
    again = simulate_dn(cube, GRID, bands, params, S_FRAME, **maps)
    assert np.array_equal(dn, again.dn)
    assert 0 < dn.mean() < params.max_dn


# ----------------------------------------------------- simulate_dn is signal_electrons + detect


def test_simulate_dn_equals_signal_electrons_then_detect_bit_for_bit() -> None:
    """AC7 pipeline: ``simulate_dn(cube, seed, maps)`` is exactly
    ``detect(signal_electrons(cube), seed, maps)``; each map changes the output when changed
    (so a dropped map, or a 50% signal error, cannot pass). Seeds from one SeedSequence."""
    spec = sensor_spec(centres_nm=(500.0, 700.0), fwhm_nm=20.0, bit_depth=12, bias_dn=5.0)
    params = detector_parameters_from_spec(spec)
    grid = SpectralGrid.regular(400.0, 900.0, 2.0)
    bands = band_set_from_spec(spec, grid)
    shape = (6, 5, 2)
    cube = np.random.default_rng(S_EQ_CUBE).uniform(0.01, 0.06, (6, 5, grid.size))
    prnu = make_prnu_map(shape, relative_std=0.05, seed=S_EQ_PRNU)
    drnu = make_dark_current_map(shape, relative_std=0.5, seed=S_EQ_DRNU)
    offset = make_offset_map(shape, std_electrons=5.0, seed=S_EQ_OFFSET)
    maps = {"prnu_gain": prnu, "dark_current_gain": drnu, "offset_electrons": offset}
    electrons = signal_electrons(cube, grid, bands, params)
    expected = detect(electrons, params, S_EQ_FRAME, **maps)
    got = simulate_dn(cube, grid, bands, params, S_EQ_FRAME, **maps)
    assert np.array_equal(got.dn, expected)
    assert expected.mean() > 20  # signal is present, so a signal error would show

    def render(**changes: object) -> np.ndarray:
        kw = {**maps, **changes}
        return simulate_dn(cube, grid, bands, params, S_EQ_FRAME, **kw).dn  # type: ignore[arg-type]

    assert not np.array_equal(render(prnu_gain=None), expected)
    assert not np.array_equal(render(dark_current_gain=None), expected)
    assert not np.array_equal(render(offset_electrons=None), expected)
    assert not np.array_equal(render(offset_electrons=offset + 50.0), expected)
    half = simulate_dn(cube * 0.5, grid, bands, params, S_EQ_FRAME, **maps)
    assert not np.array_equal(half.dn, expected)
    assert float(np.mean(half.dn)) < 0.7 * float(np.mean(expected))
