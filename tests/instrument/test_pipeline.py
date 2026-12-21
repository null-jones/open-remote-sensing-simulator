"""WP-1.6 AC7f: determinism and the full pipeline at 256 x 256 x 13 bands.

Measured on the development machine (Apple silicon): about 0.15 to 0.5 s and about 108 MiB
peak traced memory above the input cube (about 96 MiB of radiance blocks plus the noise stage);
thresholds below are 20 s and 200 MiB.
"""

from __future__ import annotations

import time
import tracemalloc

import numpy as np
import pytest
from tests.instrument.builders import sensor_spec

from orss.core import SpectralGrid
from orss.errors import InvalidSignalError
from orss.instrument import (
    band_set_from_spec,
    detector_parameters_from_spec,
    make_dsnu_map,
    make_prnu_map,
    simulate_dn,
)

CENTRES = tuple(float(c) for c in np.linspace(450.0, 2250.0, 13))
GRID = SpectralGrid.regular(350.0, 2500.0, 5.0)


def build() -> tuple:
    spec = sensor_spec(centres_nm=CENTRES, fwhm_nm=40.0, bit_depth=12, integration_time_s=5e-3)
    return detector_parameters_from_spec(spec), band_set_from_spec(spec, GRID)


def test_full_pipeline_bounded_memory_time_and_determinism() -> None:
    params, bands = build()
    rng_scene = np.random.default_rng(np.random.SeedSequence(160_301))
    lam = GRID.wavelength_nm
    base = (0.02 + 0.08 * np.exp(-(((lam - 700.0) / 500.0) ** 2))).astype(np.float32)
    cube = (base * rng_scene.uniform(0.5, 1.5, (256, 256, 1)).astype(np.float32)).astype(np.float32)
    assert cube.shape == (256, 256, GRID.size)
    seeds = np.random.SeedSequence(160_302).spawn(3)
    prnu = make_prnu_map((256, 256, 13), relative_std=0.01, rng=np.random.default_rng(seeds[0]))
    dsnu = make_dsnu_map((256, 256, 13), std_electrons=2.0, rng=np.random.default_rng(seeds[1]))
    tracemalloc.start()
    start = time.perf_counter()
    dn = simulate_dn(
        cube,
        GRID,
        bands,
        params,
        np.random.default_rng(seeds[2]),
        prnu_gain=prnu,
        dsnu_electrons=dsnu,
    )
    elapsed = time.perf_counter() - start
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert dn.shape == (256, 256, 13)
    assert dn.dtype == np.uint16
    assert elapsed < 20.0
    # Output-size terms: ~40 bytes per output element for the float64 noise stage (2.7e7 B)
    # plus ~3 radiance blocks (3 * 32 MiB) as documented; assert a bound with margin.
    assert peak < 200 * 2**20
    again = simulate_dn(
        cube,
        GRID,
        bands,
        params,
        np.random.default_rng(seeds[2]),
        prnu_gain=prnu,
        dsnu_electrons=dsnu,
    )
    assert np.array_equal(dn, again)
    assert 0 < dn.mean() < params.max_dn


def test_nan_radiance_is_refused_by_noise_stage() -> None:
    params, bands = build()
    cube = np.full((2, 2, GRID.size), 0.05)
    cube[0, 0, :] = np.nan
    with pytest.raises(InvalidSignalError):
        simulate_dn(cube, GRID, bands, params, np.random.default_rng(0))


def test_lazy_exports() -> None:
    """The package loads its numerical API on first use (the spec models must import light)."""
    import orss.instrument as instrument

    assert instrument.simulate_dn is simulate_dn
    assert "simulate_dn" in dir(instrument)
    with pytest.raises(AttributeError, match="no_such_name"):
        instrument.no_such_name  # noqa: B018
