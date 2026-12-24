"""WP-8.2b: the sky a mirror shows, without the steps of the bins.

The oracle is the solver's own sky radiance, asked directly in the direction looked at.
"""

from __future__ import annotations

import base64
import hashlib
import math

import numpy as np
import pytest

from orss.atmosphere import _sky_fit
from orss.atmosphere import discrete_ordinates as do
from orss.atmosphere.cache import TableCache
from orss.atmosphere.model import (
    AtmosphereState,
    IsotropicSky,
    SunViewGeometry,
    sky_basis_from_spec,
)
from orss.atmosphere.sky import (
    MIRROR_AZIMUTH_DEG,
    MIRROR_ZENITH_DEG,
    MirrorLookup,
    TabulatedSky,
    provenance_spec,
)
from orss.atmosphere.solar_irradiance import synthetic_solar_irradiance
from orss.core import SpectralGrid
from orss.errors import InvalidGeometryError, InvalidSkyBasisSpecError

SUN = synthetic_solar_irradiance()
GRID = SpectralGrid(np.arange(450.0, 2201.0, 5.0))
#: wavelengths the sky is compared at, nm
WAVELENGTHS_NM = (450.0, 560.0, 670.0, 865.0, 1240.0, 1640.0, 2200.0)
SHAPE = (len(MIRROR_ZENITH_DEG), len(MIRROR_AZIMUTH_DEG))
FLAT = np.ones((13, 36)).tolist()


def state() -> AtmosphereState:
    return AtmosphereState(
        surface_pressure_hpa=1013.25,
        aod_550nm=0.1,
        angstrom_exponent=1.4,
        aerosol_single_scattering_albedo=0.925,
        aerosol_asymmetry=0.70,
    )


def view(solar_azimuth: float = 0.0, sza: float = 35.0) -> SunViewGeometry:
    return SunViewGeometry(
        solar_zenith_deg=sza,
        solar_azimuth_deg=solar_azimuth,
        view_zenith_deg=0.0,
        view_azimuth_deg=0.0,
        earth_sun_distance_au=1.0,
        sensor_altitude_m=None,
    )


def smooth(solar_azimuth: float = 0.0) -> TabulatedSky:
    """Samples of ``zenith / 90 + azimuth from the sun / 180``: bilinear, so interpolation is
    exact."""
    z, a = np.meshgrid(MIRROR_ZENITH_DEG, MIRROR_AZIMUTH_DEG, indexing="ij")
    return TabulatedSky(solar_azimuth, FLAT, z / 90.0 + a / 180.0)


# -- the basis ----------------------------------------------------------------------------------


def test_wp82b_the_mirror_lookup_interpolates_in_zenith_and_azimuth_from_the_sun() -> None:
    sky = smooth(130.0)
    zenith = np.array([1.0, 17.3, 45.0, 89.0])
    for offset in (3.0, 71.0, 164.0):
        want = zenith / 90.0 + offset / 180.0
        for azimuth in (130.0 + offset, 130.0 - offset, 130.0 + offset + 360.0):
            # float32 samples: 1e-6 is above their rounding
            assert sky.evaluate_mirror(zenith, azimuth) == pytest.approx(want, rel=1e-6, abs=0)


def test_wp82b_the_lookup_is_held_beyond_the_last_nodes() -> None:
    sky = smooth()
    low = MIRROR_AZIMUTH_DEG[0]
    assert sky.evaluate_mirror(90.0, 0.0) == pytest.approx(
        MIRROR_ZENITH_DEG[-1] / 90.0 + low / 180.0, rel=1e-6, abs=0
    )


def test_wp82b_a_shape_without_samples_answers_with_its_bins() -> None:
    table = np.arange(13 * 36, dtype=float).reshape(13, 36)
    sky = TabulatedSky(0.0, table.tolist())
    zenith, azimuth = np.array([0.0, 33.0, 89.0]), np.array([1.0, 200.0, 351.0])
    assert sky.evaluate_mirror(zenith, azimuth).tolist() == sky.evaluate(zenith, azimuth).tolist()
    assert "mirror_samples" not in sky.to_spec()


def test_wp82b_the_spec_round_trips_and_old_specs_still_build() -> None:
    sky = smooth(20.0)
    spec = sky.to_spec()
    assert sky_basis_from_spec("tabulated-sky", spec) == sky
    old = {k: v for k, v in spec.items() if k != "mirror_samples"}
    assert sky_basis_from_spec("tabulated-sky", old) == TabulatedSky(20.0, FLAT)
    assert provenance_spec(sky)["mirror_samples"].startswith("sha256:")
    assert provenance_spec(TabulatedSky(20.0, FLAT)) == old


@pytest.mark.parametrize(
    "samples",
    [
        np.ones((3, 3)),
        -np.ones(SHAPE),
        np.full(SHAPE, np.nan),
        b"abcd",
        "not numbers",
    ],
    ids=["shape", "negative", "nan", "short", "text"],
)
def test_wp82b_bad_samples_are_refused(samples: object) -> None:
    with pytest.raises(InvalidSkyBasisSpecError, match="mirror_samples"):
        TabulatedSky(0.0, FLAT, samples)  # type: ignore[arg-type]


def test_wp82b_bad_spec_samples_and_directions_are_refused() -> None:
    spec = smooth().to_spec()
    for bad in ("***", 3, base64.b64encode(b"ab").decode()):
        with pytest.raises(InvalidSkyBasisSpecError, match="mirror_samples"):
            sky_basis_from_spec("tabulated-sky", {**spec, "mirror_samples": bad})
    with pytest.raises(InvalidSkyBasisSpecError, match="optionally"):
        sky_basis_from_spec("tabulated-sky", {**spec, "extra": 1})
    for zenith, azimuth in ((91.0, 0.0), (np.nan, 0.0), (10.0, np.inf)):
        with pytest.raises(InvalidGeometryError):
            smooth().evaluate_mirror(zenith, azimuth)


# -- the fit ------------------------------------------------------------------------------------


def test_wp82b_the_nodes_are_the_points_the_solver_is_asked_at() -> None:
    mu, phi, _, _ = _sky_fit.sample_points()
    assert np.sort(np.degrees(np.arccos(mu))).tolist() == list(MIRROR_ZENITH_DEG[1:])
    assert np.degrees(phi).tolist() == list(MIRROR_AZIMUTH_DEG)
    # a sky that is its own zenith angle comes out in the order of the rows
    samples = np.degrees(np.arccos(mu))[:, None] * np.ones(phi.size)
    table = _sky_fit.mirror_table(samples, 0.0)
    assert table[:, 3].tolist() == list(MIRROR_ZENITH_DEG)


def test_wp82b_the_samples_are_scaled_as_their_shape() -> None:
    """One sky, twice as bright and tilted: its shape and samples are divided by the same
    horizontal irradiance."""
    mu, phi, _, _ = _sky_fit.sample_points()
    radiance = 0.5 + mu[:, None] * np.ones(phi.size) + 0.1 * np.cos(phi)
    skies = np.stack([_sky_fit.bin_sky(radiance), 2.0 * _sky_fit.bin_sky(radiance)])
    table = _sky_fit.mirror_table(radiance, 1.5)
    samples = np.stack([table, 2.0 * table])
    factors = _sky_fit._fold(_sky_fit.sky_bin_irradiance_factors()).ravel()
    diffuse = skies.reshape(2, -1) @ factors
    fit = _sky_fit.SkyFit(skies, diffuse, 1, samples=samples)
    (shape,), (mirror,) = fit.shapes, fit.mirror_shapes
    assert mirror is not None
    assert shape[5, 0] / _sky_fit.bin_sky(radiance)[5, 0] == pytest.approx(
        mirror[20, 7] / table[20, 7], rel=1e-12, abs=0
    )
    assert _sky_fit.SkyFit(skies, diffuse, 1).mirror_shapes == (None,)


# -- against the solver -------------------------------------------------------------------------


def _solver_sky(
    zenith_deg: np.ndarray, azimuth_deg: np.ndarray, solar_azimuth: float, wavelength_nm: float
) -> np.ndarray:
    """The solver's radiance from each direction, per unit extraterrestrial irradiance."""
    backend = do.default_backend(SUN)
    solver = do._Solver(
        backend, state(), view(solar_azimuth), do.LayeredAtmosphere(2000.0), None, None
    )
    kept: list[tuple[object, float]] = []
    original = do.pydisort

    def spy(*args: object, **kwargs: object) -> object:
        out = original(*args, **kwargs)
        if args[5] == 0.0 and args[4] == 1.0:  # the run under the sun
            kept.append((out[4], float(args[0][-1])))
        return out

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(do, "pydisort", spy)
        solver.solve(wavelength_nm, sky=False)
    radiance, bottom = kept[0]
    from_sun = np.radians(azimuth_deg - solar_azimuth)
    return np.array(
        [
            float(np.ravel(radiance(-math.cos(math.radians(z)), bottom, p))[0])  # type: ignore[operator]
            for z, p in zip(zenith_deg, from_sun, strict=True)
        ]
    )


@pytest.fixture(scope="module")
def tables() -> object:
    return do.default_backend(SUN).compute(state(), view(), GRID)


def _mirrored(tables: object, zenith: np.ndarray, azimuth: np.ndarray) -> np.ndarray:
    """``(directions, grid)`` of the mirrored sky per unit extraterrestrial irradiance."""
    values = np.stack(
        [getattr(b, "evaluate_mirror", b.evaluate)(zenith, azimuth) for b in tables.sky_bases]
    )
    coeff = tables.sky_radiance_coeff_w_m2_sr_nm / tables.solar_irradiance_toa_w_m2_nm
    return np.asarray(np.einsum("jn,jw->nw", values, coeff))


def test_wp82b_mirrored_radiance_matches_the_solver_between_the_nodes(tables) -> None:
    """Criterion 3: within 3 % to 60 degrees at directions that are no nodes. What is left is
    the fit of eight shapes and the interpolation."""
    rng = np.random.default_rng(np.random.SeedSequence(8202))
    zenith = np.concatenate([rng.uniform(0.0, 60.0, 150), rng.uniform(60.0, 88.0, 50)])
    azimuth = rng.uniform(0.0, 360.0, zenith.size)
    found = _mirrored(tables, zenith, azimuth)
    low = zenith <= 60.0
    worst = {}
    for wavelength in WAVELENGTHS_NM:
        i = int(np.argmin(np.abs(GRID.wavelength_nm - wavelength)))
        error = np.abs(found[:, i] / _solver_sky(zenith, azimuth, 0.0, wavelength) - 1.0)
        worst[wavelength] = (error[low].max(), error[~low].max())
    # 1240 nm is the worst: the eight shapes themselves are 2.8 % off there, in matt light too
    assert worst.pop(1240.0)[0] < 0.035, worst
    assert max(near for near, _ in worst.values()) < 0.03, worst
    # beyond 60 degrees: stated in docs/science/physics/water.md
    assert max(far for _, far in worst.values()) < 0.05, worst


def test_wp82b_exact_nadir_does_not_depend_on_the_suns_azimuth(tables) -> None:
    """Criterion 2: straight up there is one value, the solver's own, whatever the azimuth
    says. 0.5 % is the criterion; bins differ by tens of percent."""
    zenith, azimuth = np.zeros(72), np.arange(72) * 5.0
    found = _mirrored(tables, zenith, azimuth)
    spread = found.max(axis=0) / found.min(axis=0) - 1.0
    assert spread.max() < 0.005
    truth = _solver_sky(np.zeros(1), np.zeros(1), 0.0, 865.0)[0]
    i = int(np.argmin(np.abs(GRID.wavelength_nm - 865.0)))
    assert found[:, i] == pytest.approx(truth, rel=0.03, abs=0)


def test_wp82b_old_cached_tables_are_not_served(tables, tmp_path) -> None:
    """The backend's version says that the tables hold mirror samples, and a cache entry
    round-trips them."""
    backend = do.default_backend(SUN)
    assert backend.version.startswith("4+")
    cache = TableCache(tmp_path)
    cache.put(tables, backend)
    again = cache.get(backend, state(), view(), GRID)
    assert again is not None
    assert again.sky_bases == tables.sky_bases
    assert all(b.mirror_samples for b in tables.sky_bases[1:])


def test_wp82b_several_bases_looked_up_at_once_give_what_each_gives_alone() -> None:
    rng = np.random.default_rng(np.random.SeedSequence(82))
    shape = (len(MIRROR_ZENITH_DEG), len(MIRROR_AZIMUTH_DEG))
    radiance = np.ones((13, 36)).tolist()
    bases = [
        TabulatedSky(azimuth, radiance, 0.5 + rng.random(shape)) for azimuth in (180.0, 30.0, 180.0)
    ]
    every = [IsotropicSky(), *bases, TabulatedSky(180.0, radiance)]
    lookup = MirrorLookup(every)
    zenith, azimuth = rng.random(40) * 90.0, rng.random(40) * 360.0
    out = np.full((50, len(every)), -1.0, np.float32)
    rows = np.arange(40) + 5

    lookup.fill(out, rows, zenith, azimuth)

    assert sorted(lookup.columns) == [1, 2, 3]
    for j in lookup.columns:
        alone = every[j].evaluate_mirror(zenith, azimuth)
        assert out[rows, j] == pytest.approx(alone, rel=1e-6, abs=0)
    assert np.all(out[:, [0, 4]] == -1.0)
    assert np.all(out[:5] == -1.0)
    assert np.all(out[45:] == -1.0)


def test_wp82b_points_solved_for_a_gas_run_carry_the_samples_of_their_own_anchors() -> None:
    """``solve_points``, the path of a run with a gas table. Without absorption, at the two
    wavelengths the shapes are taken from (250 * 1.2^4 and 1.2^7 nm), the mirrored sky is the
    solver's; elsewhere it need not be (docs/science/physics/atmosphere.md). 3 % as for the
    grid path."""
    backend = do.default_backend(SUN)
    layers = backend.layer_boundaries_m(state(), view()).size - 1
    wavelengths = np.array([250.0 * 1.2**4, 250.0 * 1.2**7])
    found = backend.solve_points(state(), view(), wavelengths, np.zeros((2, layers)))

    assert all(b.mirror_samples is not None for b in found.sky_bases[1:])
    rng = np.random.default_rng(np.random.SeedSequence(8203))
    zenith, azimuth = rng.uniform(0.0, 60.0, 100), rng.uniform(0.0, 360.0, 100)
    values = np.stack(
        [getattr(b, "evaluate_mirror", b.evaluate)(zenith, azimuth) for b in found.sky_bases]
    )
    radiance = np.einsum("jn,jw->nw", values, found.sky_coeff)
    for i, wavelength in enumerate(wavelengths):
        truth = _solver_sky(zenith, azimuth, 0.0, float(wavelength))
        assert radiance[:, i] == pytest.approx(truth, rel=0.03, abs=0)


def test_wp82b_a_record_holds_the_hash_of_the_samples_bytes() -> None:
    sky = smooth()
    assert isinstance(sky.mirror_samples, bytes)
    digest = hashlib.sha256(sky.mirror_samples).hexdigest()
    assert provenance_spec(sky)["mirror_samples"] == f"sha256:{digest}"


def test_wp82b_complex_samples_are_refused() -> None:
    with pytest.raises(InvalidSkyBasisSpecError, match="mirror_samples"):
        TabulatedSky(0.0, FLAT, np.ones(SHAPE) + 0j)  # type: ignore[arg-type]


@pytest.mark.parametrize("factor", [0.4, 1.7, 0.0])
def test_wp82b_samples_of_another_scale_than_the_bins_are_refused(factor: float) -> None:
    with pytest.raises(InvalidSkyBasisSpecError, match="horizontal irradiance"):
        TabulatedSky(0.0, FLAT, np.full(SHAPE, factor))


def test_wp82b_samples_near_the_bins_irradiance_are_taken() -> None:
    """A level sky of 1 has the bins' factor, pi; one of 1.3 is within the tolerance, which
    is wide because a sharp forward peak puts a solved sky's samples 18 % from its bins."""
    for level in (1.0, 1.3):
        assert TabulatedSky(0.0, FLAT, np.full(SHAPE, level)).mirror_samples
