"""WP-1.4k: simulations use the multiple-scattering atmosphere, through the service."""

import itertools
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from orss.atmosphere.gas import GasTable, save_gas_table
from orss.atmosphere.solar_irradiance import SolarSpectrum, solar_irradiance_from_arrays
from orss.atmosphere.spec.models import AtmosphereSpec
from orss.core import SpectralGrid
from orss.errors import SpecValidationError
from orss.instrument.spec.models import Platform
from orss.render.assembly import ReflectanceBackground, assemble_radiance
from orss.render.transfer import TransferBlock
from orss.scene.spec.models import SunAngles
from orss.services.atmosphere import AtmosphereSetup, resolve_atmosphere
from orss.services.run.notes import key_notes
from orss.services.specs.acquisition import EffectiveAcquisition
from orss.services.specs.presets import load_preset

FLAT = solar_irradiance_from_arrays([300.0, 2600.0], [1.5, 1.5], label="flat (test)")
SZA, VZA = 35.0, 10.0
MU0, MUV = math.cos(math.radians(SZA)), math.cos(math.radians(VZA))
# O2 above 1013.25 hPa: 0.2095 p / (g M), molecules per cm2 (independent of the reader).
O2_COLUMN_CM2 = 0.2095 * 101325.0 / (9.80665 * 28.9644e-3) * 6.02214076e23 / 1e4
STRONG, WEAK = 1.0, 0.1  # vertical optical depths of the two points in an absorbing cell


@pytest.fixture(autouse=True)
def _no_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("ORSS_GAS_TABLE", "ORSS_ATMOSPHERE_WORKERS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ORSS_TABLE_CACHE", "off")
    monkeypatch.setenv("ORSS_ATMOSPHERE_WORKERS", "1")


def acquisition(altitude_m: float = 786_000.0) -> EffectiveAcquisition:
    sun = SunAngles(type="angles", solar_zenith_deg=SZA, solar_azimuth_deg=150)
    platform = Platform(type="fixed", altitude_m=altitude_m, view_zenith_deg=VZA)
    return EffectiveAcquisition(
        None,
        sun.solar_zenith_deg,
        sun.solar_azimuth_deg,
        1.0,
        None,
        platform.view_zenith_deg,
        platform.view_azimuth_deg,
        platform.altitude_m,
        (0.0, 0.0),
        {"solar_zenith_deg": "scene:/sun/solar_zenith_deg"},
    )


def spec(**model: Any) -> AtmosphereSpec:
    model = {"type": "standard_profile", "profile": "us_standard_1976", **model}
    return AtmosphereSpec.model_validate(
        {"kind": "atmosphere", "schema_version": 0, "model": model}
    )


def resolve(
    atmosphere: AtmosphereSpec,
    grid: SpectralGrid,
    *,
    altitude_m: float = 786_000.0,
    gas_table: GasTable | str | Path | None = None,
    solar: SolarSpectrum = FLAT,
    use_gas_table: bool = True,
) -> AtmosphereSetup:
    return resolve_atmosphere(
        atmosphere,
        acquisition=acquisition(altitude_m),
        solar_1au=solar,
        grid=grid,
        gas_table=gas_table,
        use_gas_table=use_gas_table,
    )


def table(start_nm: float, cells: int, absorbing: range) -> GasTable:
    """2 nm cells, two equal-weight points each; O2 absorbs in the ``absorbing`` cells."""
    edges = start_nm + 2.0 * np.arange(cells + 1)
    cell = np.repeat(np.arange(cells), 2)
    sigma = np.zeros(2 * cells)
    for c in absorbing:
        sigma[2 * c : 2 * c + 2] = np.array([STRONG, WEAK]) / O2_COLUMN_CM2
    return GasTable(
        cell_edges_nm=edges,
        point_cell=cell,
        wavelength_nm=edges[cell] + np.tile([0.5, 1.5], cells),
        weight=np.full(2 * cells, 0.5),
        pressure_hpa=np.array([1e-6, 1.0, 100.0, 1100.0]),
        temperature_k=np.array([150.0, 200.0, 300.0, 400.0]),
        water_mole_fraction=np.array([0.0]),
        cross_section_cm2={"O2": np.broadcast_to(sigma, (4, 4, sigma.size)).copy()},
        wavelength_medium="vacuum",
        provenance="constant cross-sections (test)",
        source_terms="none; invented",
    )


def lambertian(tables: Any, rho: float) -> np.ndarray:
    """At-sensor radiance of a uniform Lambertian scene through assembly."""
    n = tables.grid.size
    k_sky = np.stack(
        [
            np.full((2, 2, n), rho * basis.horizontal_irradiance_factor / math.pi)
            for basis in tables.sky_bases
        ]
    )
    block = TransferBlock(
        wavelength_nm=tables.grid.wavelength_nm,
        k_dir=np.full((2, 2, n), rho * MU0 / math.pi),
        k_sky=k_sky,
    )
    background = ReflectanceBackground(
        name="uniform", wavelength_nm=tables.grid.wavelength_nm, reflectance=np.full(n, rho)
    )
    radiance = assemble_radiance(block, tables, environment=background).radiance_w_m2_sr_nm
    result: np.ndarray = radiance[0, 0]
    return result


def closed_form(setup: AtmosphereSetup, rho: float, wavelength_nm: Any, tau: Any) -> np.ndarray:
    """``L_path + (T + t_d) rho E_g / (pi (1 - s rho))`` from the solver, per wavelength."""
    backend: Any = setup.backend
    depth = np.zeros((len(wavelength_nm), len(backend.layer_boundaries_m(*_case(setup))) - 1))
    depth[:, -1] = tau  # all in the lowest layer; callers check this is immaterial
    point = backend.solve_points(*_case(setup), wavelength_nm, depth)
    e0 = 1.5 / setup.geometry.earth_sun_distance_au**2
    ground = e0 * (point.transmittance_down * MU0 + point.diffuse_irradiance)
    surface = rho * ground / (math.pi * (1.0 - point.spherical_albedo * rho))
    up = point.transmittance_up + point.transmittance_up_diffuse
    result: np.ndarray = e0 * point.path_radiance + up * surface
    return result


def _case(setup: AtmosphereSetup) -> tuple[Any, Any]:
    return setup.state, setup.geometry


@pytest.mark.parametrize("altitude_m", [786_000.0, 3000.0])
def test_uniform_lambertian_scene_equals_the_closed_form(altitude_m: float) -> None:
    grid = SpectralGrid([450.0, 550.0, 670.0, 865.0, 1600.0])
    setup = resolve(spec(aod_550nm=0.3), grid, altitude_m=altitude_m)
    got = lambertian(setup.compute_tables(), 0.4)
    want = closed_form(setup, 0.4, grid.wavelength_nm, 0.0)
    assert got == pytest.approx(want, rel=1e-3, abs=0)


def test_drone_sees_far_less_path_radiance_than_a_satellite() -> None:
    grid = SpectralGrid([450.0, 550.0, 865.0])
    at = {
        h: resolve(spec(aod_550nm=0.2), grid, altitude_m=h).compute_tables()
        for h in (1.0, 120.0, 100_000.0, 786_000.0)
    }
    path = {h: t.path_radiance_w_m2_sr_nm for h, t in at.items()}
    # 120 m holds 1.4 % of the molecules and 6 % of the aerosol (2 km scale height).
    assert (path[120.0] < 0.15 * path[786_000.0]).all()
    assert (path[1.0] < 0.002 * path[786_000.0]).all()
    assert path[100_000.0] == pytest.approx(path[786_000.0], rel=1e-9, abs=0)
    up = at[1.0].transmittance_up + at[1.0].transmittance_up_diffuse
    assert up == pytest.approx(1.0, abs=1e-3)


def test_visible_sky_of_the_clear_summer_preset_matches_an_independent_solver() -> None:
    """Diffuse fraction of the horizontal irradiance, sun at 35 degrees.

    Oracle: the scientific reviewer's own adding-doubling solver (not part of the repository),
    one homogeneous layer with the preset's state (1013.25 hPa, AOD 0.1, exponent 1.4, single
    scattering albedo 0.925, asymmetry 0.7) and this package's Rayleigh and aerosol depths.
    It does not layer the atmosphere, which hardly matters to a flux at the ground.
    """
    preset = load_preset("atmosphere", "midlatitude_summer_clear")
    assert isinstance(preset, AtmosphereSpec)
    tables = resolve(preset, SpectralGrid([450.0, 550.0, 650.0])).compute_tables()
    diffuse = sum(
        coeff * basis.horizontal_irradiance_factor
        for coeff, basis in zip(tables.sky_radiance_coeff_w_m2_sr_nm, tables.sky_bases, strict=True)
    )
    fraction = diffuse / (diffuse + MU0 * tables.direct_irradiance_normal_w_m2_nm)
    assert fraction == pytest.approx([0.23997, 0.14847, 0.10390], rel=1e-2, abs=0)


def test_absorption_band_has_the_two_way_depth_in_narrow_and_broad_bins() -> None:
    # At 2000 nm without aerosol there is hardly any scattering (Rayleigh depth 0.0005).
    gas = table(1990.0, 20, range(5, 10))  # absorbs 2000 to 2010 nm
    clear = spec(aod_550nm=0.0)
    mass = 1 / MU0 + 1 / MUV
    band = 0.5 * (math.exp(-STRONG * mass) + math.exp(-WEAK * mass))
    narrow = resolve(clear, SpectralGrid(np.arange(1991.0, 2030.0, 2.0)), gas_table=gas)
    tables = narrow.compute_tables()
    ratio = tables.two_way_direct_w_m2_nm / 1.5
    assert ratio[5:10] == pytest.approx(band, rel=3e-3, abs=0)
    assert ratio[[0, 4, 10, 19]] == pytest.approx(1.0, rel=3e-3, abs=0)
    # Not the product of the two mean transmittances, which is 0.37 and not 0.45.
    means = [0.5 * (math.exp(-STRONG / mu) + math.exp(-WEAK / mu)) for mu in (MU0, MUV)]
    assert band > 1.15 * means[0] * means[1]
    # Broad bins, 1996-2006 and 2006-2016 nm, of which 60 % and 40 % absorb.
    broad = resolve(clear, SpectralGrid([1996.0, 2016.0]), gas_table=gas).compute_tables()
    assert broad.two_way_direct_w_m2_nm / 1.5 == pytest.approx(
        [0.6 * band + 0.4, 0.4 * band + 0.6], rel=3e-3, abs=0
    )


def test_coupling_and_adjacency_are_formed_at_the_points(tmp_path: Path) -> None:
    """A uniform scene equals the mean over the points of the closed form, with scattering
    and line structure together; products of band means are several percent off."""
    gas = table(740.0, 20, range(10, 15))  # absorbs 760 to 770 nm
    path = tmp_path / "o2.npz"
    save_gas_table(gas, path)
    grid = SpectralGrid(np.arange(741.0, 780.0, 2.0))
    setup = resolve(spec(aod_550nm=0.4), grid, gas_table=path)
    tables = setup.compute_tables()
    assert tables.line_products is not None
    assert gas.content_sha256 in tables.line_products.gas_absorption
    rho = 0.6
    got = lambertian(tables, rho)
    backend: Any = setup.backend
    from orss.atmosphere.gas import layer_optical_depth, standard_profile

    depth = layer_optical_depth(
        gas, standard_profile(), backend.layer_boundaries_m(*_case(setup))
    ).optical_depth.T
    point = backend.solve_points(*_case(setup), gas.wavelength_nm, depth)
    ground = 1.5 * (point.transmittance_down * MU0 + point.diffuse_irradiance)
    up = point.transmittance_up + point.transmittance_up_diffuse
    want = 1.5 * point.path_radiance + up * rho * ground / (
        math.pi * (1.0 - point.spherical_albedo * rho)
    )
    assert got == pytest.approx(want.reshape(20, 2).mean(axis=1), rel=1e-3, abs=0)
    out = tables.line_products
    naive = tables.transmittance_up_diffuse * tables.direct_irradiance_normal_w_m2_nm
    assert np.abs(out.adjacent_direct_w_m2_nm / naive - 1)[10:15].max() > 0.03
    # Same input, same bytes; also through the cache.
    again = resolve(spec(aod_550nm=0.4), grid, gas_table=path).compute_tables()
    assert again.content_hash() == tables.content_hash()


def test_coupling_over_a_bright_surface_in_blue_haze() -> None:
    """Reflectance 0.9 under haze at 450 nm: the light goes to and fro often enough that the
    series in ``r - r0`` needs its later terms (cut to one, the radiance is per cent off).
    Oracle: the closed form ``1 / (1 - s r)`` from the solver at every point."""
    gas = table(440.0, 10, range(3, 7))
    grid = SpectralGrid(np.arange(441.0, 460.0, 2.0))
    setup = resolve(spec(aod_550nm=1.0), grid, gas_table=gas)
    got = lambertian(setup.compute_tables(), 0.9)
    backend: Any = setup.backend
    from orss.atmosphere.gas import layer_optical_depth, standard_profile

    depth = layer_optical_depth(
        gas, standard_profile(), backend.layer_boundaries_m(*_case(setup))
    ).optical_depth.T
    point = backend.solve_points(*_case(setup), gas.wavelength_nm, depth)
    assert point.spherical_albedo.max() > 0.25
    ground = 1.5 * (point.transmittance_down * MU0 + point.diffuse_irradiance)
    up = point.transmittance_up + point.transmittance_up_diffuse
    want = 1.5 * point.path_radiance + up * 0.9 * ground / (
        math.pi * (1.0 - point.spherical_albedo * 0.9)
    )
    assert got == pytest.approx(want.reshape(10, 2).mean(axis=1), rel=4e-3, abs=0)


def test_cache_returns_the_same_tables(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gas = table(740.0, 4, range(1, 3))
    grid = SpectralGrid([743.0, 745.0])
    first = resolve(spec(aod_550nm=0.1), grid, gas_table=gas).compute_tables()
    monkeypatch.setenv("ORSS_TABLE_CACHE", str(tmp_path))
    stored = resolve(spec(aod_550nm=0.1), grid, gas_table=gas).compute_tables()
    entries = list(tmp_path.rglob("*.npz"))
    assert len(entries) == 1
    read = resolve(spec(aod_550nm=0.1), grid, gas_table=gas).compute_tables()
    assert first == stored == read
    assert read.content_hash() == first.content_hash()
    # Another table is another entry, never the first one's result.
    other = table(740.0, 4, range(2, 4))
    second = resolve(spec(aod_550nm=0.1), grid, gas_table=other).compute_tables()
    assert second != first
    assert len(list(tmp_path.rglob("*.npz"))) == 2


def test_without_a_table_the_warning_says_which_bands_suffer() -> None:
    setup = resolve(spec(aod_550nm=0.1), SpectralGrid([700.0, 800.0, 900.0, 1000.0]))
    (warning,) = [w for w in setup.warnings if w.path == "/model/profile"]
    assert "758 to 770 nm (oxygen)" in warning.message
    assert "gas table" in warning.message
    assert "ORSS_" not in warning.message
    assert "carbon dioxide" not in warning.message


def test_the_table_is_named_by_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "t.npz"
    save_gas_table(table(740.0, 4, range(1, 3)), path)
    monkeypatch.setenv("ORSS_GAS_TABLE", str(path))
    setup = resolve(spec(aod_550nm=0.1), SpectralGrid([743.0, 745.0]))
    assert getattr(setup.backend, "gas_table", None) is not None
    assert not any("no gas absorption" in w.message for w in setup.warnings)


@pytest.mark.parametrize(
    ("variable", "value", "named"),
    [
        ("ORSS_GAS_TABLE", "/nonexistent/table.npz", "ORSS_GAS_TABLE"),
        ("ORSS_ATMOSPHERE_WORKERS", "many", "ORSS_ATMOSPHERE_WORKERS"),
    ],
)
def test_errors_name_what_is_wrong(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variable: str, value: str, named: str
) -> None:
    path = tmp_path / "t.npz"
    save_gas_table(table(740.0, 4, range(1, 3)), path)
    monkeypatch.setenv("ORSS_GAS_TABLE", str(path))
    monkeypatch.setenv(variable, value)
    with pytest.raises(SpecValidationError, match=named):
        resolve(spec(aod_550nm=0.1), SpectralGrid([743.0, 745.0]))


def test_a_grid_outside_the_table_is_refused_before_computing() -> None:
    with pytest.raises(SpecValidationError, match="covers 740 to 748 nm"):
        resolve(
            spec(aod_550nm=0.1),
            SpectralGrid([550.0, 560.0]),
            gas_table=table(740.0, 4, range(1, 3)),
        )


@pytest.mark.parametrize("distance_au", [0.983, 1.017])
@pytest.mark.parametrize("with_gas", [False, True])
def test_every_irradiance_and_radiance_follows_the_inverse_square_law(
    distance_au: float, with_gas: bool
) -> None:
    """Exact: twice over (no factor, or a factor applied twice) is off by 3.4 % or more."""
    gas = table(740.0, 4, range(1, 3)) if with_gas else None
    setup = resolve(spec(aod_550nm=0.2), SpectralGrid([743.0, 745.0]), gas_table=gas)
    near, far = (
        setup.backend.compute(
            setup.state, replace(setup.geometry, earth_sun_distance_au=d), setup.grid
        )
        for d in (1.0, distance_au)
    )
    unchanged = {"transmittance_up", "transmittance_up_diffuse", "spherical_albedo"}
    unchanged.add("sky_bounce_weights")  # shares of the sky's shapes, no unit (WP-1.4p)
    arrays = near.to_arrays()
    assert len(arrays) == (14 if with_gas else 10)  # one for the ground's bounce
    for name, at_one in arrays.items():
        factor = 1.0 if name in unchanged else distance_au**-2
        assert far.to_arrays()[name] == pytest.approx(factor * at_one, rel=1e-12, abs=0), name
    # The absolute level too: the flat spectrum is 1.5 at 1 AU.
    assert far.solar_irradiance_toa_w_m2_nm == pytest.approx(1.5 * distance_au**-2, rel=1e-9)
    # solve_points is per unit irradiance: the factor is the caller's, applied once.
    backend: Any = setup.backend
    depth = np.zeros((1, len(backend.layer_boundaries_m(*_case(setup))) - 1))
    points = [
        backend.solve_points(
            setup.state,
            replace(setup.geometry, earth_sun_distance_au=d),
            np.array([744.0]),
            depth,
        )
        for d in (1.0, distance_au)
    ]
    assert np.array_equal(points[0].path_radiance, points[1].path_radiance)
    assert np.array_equal(points[0].diffuse_irradiance, points[1].diffuse_irradiance)


@pytest.mark.parametrize(("ozone_du", "low", "high"), [(300.0, 0.2, 0.2), (None, 0.18, 0.26)])
def test_ozone_comes_from_the_profile_and_is_counted_once(
    ozone_du: float | None, low: float, high: float
) -> None:
    """A table with ozone only, at 2000 nm where nothing else attenuates: the two-way loss is
    the Beer-Lambert law for the column (300 DU as asked, else the standard profile's)."""
    edges = np.arange(1990.0, 2031.0, 2.0)
    cells = edges.size - 1
    sigma = 0.2 / (300.0 * 2.6868e16)  # molecules per cm2 in one Dobson unit
    gas = replace(
        table(1990.0, cells, range(0)),
        point_cell=np.arange(cells),
        wavelength_nm=edges[:-1] + 1.0,
        weight=np.ones(cells),
        cross_section_cm2={"O3": np.full((4, 4, cells), sigma)},
    )
    model = {} if ozone_du is None else {"ozone_du": ozone_du}
    setup = resolve(spec(aod_550nm=0.0, **model), SpectralGrid([2001.0, 2011.0]), gas_table=gas)
    tables = setup.compute_tables()
    depth = -np.log(tables.two_way_direct_w_m2_nm / 1.5) / (1 / MU0 + 1 / MUV)
    assert (depth > low - 0.002).all()
    assert (depth < high + 0.002).all()


def test_the_notes_say_what_the_table_lacks() -> None:
    gas = replace(table(740.0, 4, range(1, 3)), absent=("NO2", "H2O continuum"))
    setup = resolve(spec(aod_550nm=0.1), SpectralGrid([743.0, 745.0]), gas_table=gas)
    assert setup.gas_table_absent == ("NO2", "H2O continuum")
    assert any("NO2, H2O continuum" in w.message for w in setup.warnings)
    notes = key_notes(
        {},
        sun_override=None,
        no_gas_absorption=False,
        synthetic_sun=False,
        image_surroundings=False,
        preview=False,
        gas_absent=setup.gas_table_absent,
    )
    assert [(n.code, n.text) for n in notes] == [
        ("gas_table_gaps", "The gas table lacks: NO2; H2O continuum.")
    ]


def test_beyond_the_table_only_the_gas_is_held() -> None:
    """Review of WP-1.4k, finding 1. Cells 2000-2008 nm, the last one absorbing; the grid's bins
    run from 1997 to 2015 nm. Beyond the table the gas is the end cell's, and the solar
    irradiance and the scattering are those of the wavelength itself, as without gas."""
    gas = table(2000.0, 4, range(3, 4))
    grid = SpectralGrid([1997.0, 2001.0, 2011.0, 2015.0])
    state = spec(aod_550nm=0.3)
    tables = resolve(state, grid, gas_table=gas).compute_tables()
    free = resolve(state, grid, use_gas_table=False).compute_tables()
    ratio = tables.two_way_direct_w_m2_nm / free.two_way_direct_w_m2_nm
    mass = 1 / MU0 + 1 / MUV
    band = 0.5 * (math.exp(-STRONG * mass) + math.exp(-WEAK * mass))
    assert ratio[[0, 3]] == pytest.approx([1.0, band], rel=3e-3, abs=0)
    assert tables.solar_irradiance_toa_w_m2_nm == pytest.approx(
        free.solar_irradiance_toa_w_m2_nm, rel=1e-9, abs=0
    )


def test_each_cell_takes_its_own_solar_mean() -> None:
    """A spectrum that changes from one nanometre to the next: bin i has its own value, with and
    without bins beyond the table (review finding 5; an index shifted by a few cells showed
    nothing before)."""
    wavelength = np.arange(1980.0, 2030.0, 0.5)
    values = 1.0 + 0.5 * np.sin(wavelength * 1.7)
    sun = solar_irradiance_from_arrays(wavelength, values, label="structured")
    grid = SpectralGrid(np.arange(1997.0, 2015.0))
    tables = resolve(
        spec(aod_550nm=0.1), grid, gas_table=table(2000.0, 8, range(3, 4)), solar=sun
    ).compute_tables()
    # The mean of each cell (1 nm cells below the table, 2 nm ones in it), then of the cells
    # under each bin.
    edges = np.concatenate([[1997.0, 1998.0, 1999.0], 2000.0 + 2.0 * np.arange(9)])
    means = [
        sun.on_grid(
            SpectralGrid([low - (high - low) / 2, (low + high) / 2, high + (high - low) / 2])
        ).values[1]
        for low, high in itertools.pairwise(edges)
    ]
    expected = []
    for low, high in itertools.pairwise(grid.bin_edges_nm):
        overlap = np.clip(np.minimum(edges[1:], high) - np.maximum(edges[:-1], low), 0.0, None)
        expected.append(float(overlap @ np.array(means) / overlap.sum()))
    assert tables.solar_irradiance_toa_w_m2_nm == pytest.approx(expected, rel=1e-9, abs=0)


def test_the_gases_follow_the_surface_pressure() -> None:
    """The O2 column is proportional to the surface pressure: review finding 5."""
    grid = SpectralGrid([2002.0, 2003.0])
    gas = table(2000.0, 4, range(0, 4))
    mass = 1 / MU0 + 1 / MUV
    for pressure in (1013.25, 700.0):
        state = spec(aod_550nm=0.0, surface_pressure_hpa=pressure)
        tables = resolve(state, grid, gas_table=gas).compute_tables()
        free = resolve(state, grid, use_gas_table=False).compute_tables()
        share = pressure / 1013.25
        band = 0.5 * (math.exp(-STRONG * mass * share) + math.exp(-WEAK * mass * share))
        ratio = tables.two_way_direct_w_m2_nm / free.two_way_direct_w_m2_nm
        assert ratio[0] == pytest.approx(band, rel=5e-3, abs=0)


def test_scattering_is_that_of_the_cell_centre() -> None:
    """Review finding 4: where in its cell a point's cross-section was taken changes nothing
    but the gas."""
    grid = SpectralGrid([743.0, 745.0])
    gas = table(740.0, 4, range(1, 3))
    moved = replace(gas, wavelength_nm=gas.cell_edges_nm[gas.point_cell] + np.tile([0.1, 1.9], 4))
    state = spec(aod_550nm=0.2)
    one = resolve(state, grid, gas_table=gas).compute_tables()
    two = resolve(state, grid, gas_table=moved).compute_tables()
    assert two.path_radiance_w_m2_sr_nm == pytest.approx(
        one.path_radiance_w_m2_sr_nm, rel=1e-12, abs=0
    )


def test_every_caveat_has_its_own_code_and_severity() -> None:
    notes = key_notes(
        {"paint": "illustrative: constant 0.5 typed into the document, not measured"},
        sun_override="the scene's sun is not used",
        no_gas_absorption=True,
        synthetic_sun=True,
        image_surroundings=True,
        preview=True,
        gas_absent=("NO2",),
    )
    assert {n.code: n.severity for n in notes} == {
        "preview": "caution",
        "typed_spectra": "caution",
        "no_gas_absorption": "caution",
        "gas_table_gaps": "note",
        "synthetic_sun": "caution",
        "surroundings": "note",
        "sun_from_run": "note",
    }
