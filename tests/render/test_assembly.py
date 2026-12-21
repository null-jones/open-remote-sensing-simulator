"""WP-1.12: radiance assembly against closed forms written independently of the code.

Scenes here are flat, open, Lambertian surfaces, for which the transfer is exactly
``K_dir = rho cos(sun zenith) / pi`` (per unit irradiance on a plane normal to the beam) and
``K_sky_iso = rho`` (per unit radiance of an isotropic sky).
"""

import dataclasses
import json
import math

import numpy as np
import pytest

from orss.atmosphere.analytic import AnalyticBackend
from orss.atmosphere.model import (
    AtmosphereState,
    AtmosphereTables,
    IsotropicSky,
    NoAtmosphereBackend,
    SunViewGeometry,
)
from orss.atmosphere.solar_irradiance import synthetic_solar_irradiance
from orss.core import BandSet, SpectralGrid
from orss.errors import AssemblyMismatchError, InvalidTransferError, UnphysicalEnvironmentError
from orss.instrument import band_radiance
from orss.io import Provenance
from orss.render.assembly import (
    EnvironmentAccumulator,
    assemble_block,
    assemble_radiance,
    combine_provenance,
    surface_leaving_radiance,
)
from orss.render.transfer import TransferBlock

GRID = SpectralGrid([420.0, 550.0, 670.0, 865.0, 1600.0, 2200.0])


def geometry(sun_deg: float = 35.0, view_deg: float = 0.0) -> SunViewGeometry:
    return SunViewGeometry(
        solar_zenith_deg=sun_deg,
        solar_azimuth_deg=150.0,
        view_zenith_deg=view_deg,
        view_azimuth_deg=90.0,
        earth_sun_distance_au=1.0,
    )


STATE = AtmosphereState(
    surface_pressure_hpa=1013.25,
    aod_550nm=0.15,
    angstrom_exponent=1.0,
    aerosol_single_scattering_albedo=0.9,
    aerosol_asymmetry=0.7,
)


def analytic_tables(
    sun_deg: float = 35.0, view_deg: float = 0.0, grid: SpectralGrid = GRID
) -> AtmosphereTables:
    backend = AnalyticBackend(synthetic_solar_irradiance())
    return backend.compute(STATE, geometry(sun_deg, view_deg), grid)


def hand_tables(
    *,
    s: float = 0.2,
    t_d: float = 0.1,
    t_dir: float = 0.7,
    two_way_factor: float = 1.0,
    sun_deg: float = 60.0,
    scale: float = 1.0,
) -> AtmosphereTables:
    """Round numbers: E_dir = 2 (mu0 = 0.5, so 1 on the ground), sky radiance 0.1,
    E_g = 1 + 0.1 pi, L_path = 0.05 (all times ``scale``, the solar irradiance factor)."""
    one = np.ones(2)
    products = AtmosphereTables.from_simple_products(
        grid=SpectralGrid([500.0, 600.0]),
        solar_irradiance_toa_w_m2_nm=3.0 * scale * one,
        direct_irradiance_normal_w_m2_nm=2.0 * scale * one,
        sky_bases=(IsotropicSky(),),
        sky_radiance_coeff_w_m2_sr_nm=np.full((1, 2), 0.1 * scale),
        transmittance_up=t_dir * one,
        transmittance_up_diffuse=t_d * one,
        path_radiance_w_m2_sr_nm=0.05 * scale * one,
        spherical_albedo=s * one,
        state=STATE,
        geometry=geometry(sun_deg),
        backend_name="hand",
        backend_version="1",
        solar_label="hand",
        solar_is_synthetic=True,
        approximation="hand",
    )
    return dataclasses.replace(
        products,
        two_way_direct_w_m2_nm=products.two_way_direct_w_m2_nm * two_way_factor,
        two_way_sky_w_m2_sr_nm=products.two_way_sky_w_m2_sr_nm * two_way_factor,
        two_way_resolved=True,
    )


E_G = 1.0 + 0.1 * math.pi  # E_dir mu0 + pi L_sky for hand_tables


def flat_block(
    rho: np.ndarray, sun_deg: float, grid: SpectralGrid, *, row: int = 0, col: int = 0
) -> TransferBlock:
    """Exact transfer of a flat open Lambertian surface; ``rho`` is (rows, cols, n)."""
    mu0 = math.cos(math.radians(sun_deg))
    return TransferBlock(
        wavelength_nm=grid.wavelength_nm,
        k_dir=rho * mu0 / math.pi,
        k_sky=rho[np.newaxis],
        row_offset=row,
        col_offset=col,
    )


def uniform(rho: float, shape: tuple[int, int], n: int) -> np.ndarray:
    return np.full((*shape, n), rho)


# --------------------------------------------------------------------------- uniform scene


@pytest.mark.parametrize("rho", [0.0, 0.05, 0.3, 0.8, 1.0])
@pytest.mark.parametrize(("sun_deg", "view_deg"), [(0.0, 0.0), (35.0, 20.0), (55.0, 45.0)])
def test_uniform_scene_matches_closed_form(rho: float, sun_deg: float, view_deg: float) -> None:
    """L = L_path + (T_dir + t_d) rho E_g / (pi (1 - s rho)), acceptance 0.1 %; the
    assembly is algebraically exact here, so only rounding (1e-12) is allowed."""
    tables = analytic_tables(sun_deg, view_deg)
    out = assemble_radiance(flat_block(uniform(rho, (3, 4), GRID.size), sun_deg, GRID), tables)

    e_ground = (
        tables.direct_irradiance_normal_w_m2_nm * math.cos(math.radians(sun_deg))
        + math.pi * tables.sky_radiance_coeff_w_m2_sr_nm[0]
    )
    expected = tables.path_radiance_w_m2_sr_nm + (
        tables.transmittance_up + tables.transmittance_up_diffuse
    ) * rho * e_ground / (math.pi * (1.0 - tables.spherical_albedo * rho))

    np.testing.assert_allclose(
        out.radiance_w_m2_sr_nm, np.broadcast_to(expected, (3, 4, GRID.size)), rtol=1e-12, atol=0
    )


def test_missing_coupling_and_diffuse_terms_would_show() -> None:
    """The closed-form test is sensitive: without the coupling and diffuse terms the radiance
    at 420 nm is more than 5 % lower (ADR-0001 quotes 7 to 16 % at 550 nm)."""
    tables = analytic_tables()
    out = assemble_radiance(flat_block(uniform(0.3, (1, 1), GRID.size), 35.0, GRID), tables)
    original = tables.path_radiance_w_m2_sr_nm + tables.transmittance_up * (
        0.3 * tables.global_horizontal_irradiance_w_m2_nm() / math.pi
    )
    assert out.radiance_w_m2_sr_nm[0, 0, 0] > 1.05 * original[0]


# ----------------------------------------------------------------------------- checkerboard


def test_checkerboard_adjacency_matches_hand_computation() -> None:
    s, t_d, t_dir = 0.2, 0.1, 0.7
    tables = hand_tables(s=s, t_d=t_d, t_dir=t_dir)
    rho = np.where(np.indices((4, 4)).sum(axis=0) % 2 == 0, 0.1, 0.5)
    block = flat_block(np.repeat(rho[..., None], 2, axis=2), 60.0, tables.grid)
    out = assemble_radiance(block, tables).radiance_w_m2_sr_nm[..., 0]

    rho_bar = 0.3
    gain = 1.0 / (1.0 - s * rho_bar)
    for r, sign in ((0.1, 1.0), (0.5, -1.0)):
        under_coupled = r * E_G / math.pi * (1.0 + s * rho_bar * gain)
        mean_coupled = rho_bar * E_G * gain / math.pi
        expected = 0.05 + t_dir * under_coupled + t_d * mean_coupled
        np.testing.assert_allclose(out[rho == r], expected, rtol=1e-12)
        # Against a pixel that only sees itself: brighter if dark, darker if bright.
        alone = 0.05 + (t_dir + t_d) * r * E_G * gain / math.pi
        adjacency = sign * t_d * 0.2 * E_G * gain / math.pi
        np.testing.assert_allclose(out[rho == r] - alone, adjacency, rtol=1e-10)


def test_without_coupling_and_diffuse_the_original_equation_remains() -> None:
    tables = hand_tables(s=0.0, t_d=0.0)
    rho = np.random.default_rng(1).uniform(0.0, 1.0, (5, 6, 2))
    out = assemble_radiance(flat_block(rho, 60.0, tables.grid), tables)
    expected = 0.05 + 0.7 * rho * E_G / math.pi
    np.testing.assert_allclose(out.radiance_w_m2_sr_nm, expected, rtol=1e-12)


def test_black_pixel_gets_path_radiance_plus_environment_only() -> None:
    s, t_d = 0.2, 0.1
    tables = hand_tables(s=s, t_d=t_d)
    rho = np.full((1, 2, 2), 0.6)
    rho[0, 0] = 0.0
    out = assemble_radiance(flat_block(rho, 60.0, tables.grid), tables).radiance_w_m2_sr_nm
    environment = t_d * 0.3 * E_G / (math.pi * (1.0 - s * 0.3))
    np.testing.assert_allclose(out[0, 0], 0.05 + environment, rtol=1e-12)


def test_the_two_way_fields_are_used_not_transmittance_times_irradiance() -> None:
    """A line-resolving backend's two-way products differ from the plain products."""
    tables = hand_tables(s=0.0, t_d=0.0, two_way_factor=0.5)
    out = assemble_radiance(flat_block(uniform(0.4, (1, 1), 2), 60.0, tables.grid), tables)
    np.testing.assert_allclose(out.radiance_w_m2_sr_nm, 0.05 + 0.5 * 0.7 * 0.4 * E_G / math.pi)


def test_no_atmosphere_gives_the_vacuum_radiance() -> None:
    tables = NoAtmosphereBackend(synthetic_solar_irradiance()).compute(STATE, geometry(40.0), GRID)
    out = assemble_radiance(flat_block(uniform(0.25, (2, 2), GRID.size), 40.0, GRID), tables)
    expected = 0.25 * tables.solar_irradiance_toa_w_m2_nm * math.cos(math.radians(40.0)) / math.pi
    np.testing.assert_allclose(out.radiance_w_m2_sr_nm, np.tile(expected, (2, 2, 1)), rtol=1e-12)


def test_energy_the_reflected_radiance_stays_below_a_perfect_reflector() -> None:
    """No surface brighter than rho = 1 can be produced by rho < 1, and radiance rises with
    rho; a factor of pi error would break the no-atmosphere bound E cos(theta) / pi."""
    tables = analytic_tables()
    values = [
        assemble_radiance(
            flat_block(uniform(r, (1, 1), GRID.size), 35.0, GRID), tables
        ).radiance_w_m2_sr_nm[0, 0]
        for r in (0.0, 0.5, 1.0)
    ]
    assert np.all(values[1] > values[0] + 1e-6)
    assert np.all(values[2] > values[1] + 1e-6)
    reflected_bound = tables.solar_irradiance_toa_w_m2_nm * math.cos(math.radians(35.0)) / math.pi
    assert np.all(values[2] - values[0] < reflected_bound)


def test_linear_in_the_solar_irradiance() -> None:
    rho = np.random.default_rng(2).uniform(0.0, 0.9, (3, 3, 2))
    block = flat_block(rho, 60.0, hand_tables().grid)
    one = assemble_radiance(block, hand_tables()).radiance_w_m2_sr_nm
    three = assemble_radiance(block, hand_tables(scale=3.0)).radiance_w_m2_sr_nm
    np.testing.assert_allclose(three, 3.0 * one, rtol=1e-12)


# --------------------------------------------------------------------------------- tiling


def random_scene(rows: int, cols: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(3)
    k_dir = rng.uniform(0.0, 0.3, (rows, cols, GRID.size))
    k_sky = rng.uniform(0.0, 0.9, (1, rows, cols, GRID.size))
    k_dir[1, 2, 3] = np.nan
    return k_dir, k_sky


@pytest.mark.parametrize(("tile_rows", "tile_cols"), [(1, 1), (2, 3), (7, 2), (3, 11)])
def test_result_does_not_depend_on_tiling(tile_rows: int, tile_cols: int) -> None:
    tables = analytic_tables()
    k_dir, k_sky = random_scene(7, 11)

    def block(r: int, c: int, h: int, w: int) -> TransferBlock:
        return TransferBlock(
            wavelength_nm=GRID.wavelength_nm,
            k_dir=k_dir[r : r + h, c : c + w],
            k_sky=k_sky[:, r : r + h, c : c + w],
            row_offset=r,
            col_offset=c,
        )

    whole = assemble_radiance(block(0, 0, 7, 11), tables).radiance_w_m2_sr_nm
    tiles = [
        block(r, c, tile_rows, tile_cols)
        for r in range(0, 7, tile_rows)
        for c in range(0, 11, tile_cols)
    ]
    accumulator = EnvironmentAccumulator(tables, (7, 11))
    for tile in reversed(tiles):
        accumulator.add(tile)
    environment = accumulator.finalize()
    stitched = np.full_like(whole, -1.0)
    for tile in tiles:
        out = assemble_block(tile, tables, environment)
        rows, cols = tile.shape
        stitched[out.row_offset : out.row_offset + rows, out.col_offset : out.col_offset + cols] = (
            out.radiance_w_m2_sr_nm
        )
    # Bit-identical by construction: the mean is summed in integers.
    np.testing.assert_array_equal(stitched, whole)


# -------------------------------------------------------------------------------- missing


def test_missing_values_stay_missing_and_leave_the_mean() -> None:
    s, t_d = 0.2, 0.1
    tables = hand_tables(s=s, t_d=t_d)
    rho = np.full((1, 3, 2), 0.3)
    rho[0, 1] = 0.6
    rho[0, 2, 0] = np.nan  # missing at the first wavelength only
    block = flat_block(rho, 60.0, tables.grid)
    accumulator = EnvironmentAccumulator(tables, (1, 3))
    accumulator.add(block)
    environment = accumulator.finalize()
    np.testing.assert_array_equal(environment.valid_pixels, [2, 3])
    np.testing.assert_allclose(environment.reflectance, [0.45, 0.4], rtol=1e-12)

    out = assemble_block(block, tables, environment).radiance_w_m2_sr_nm
    assert math.isnan(out[0, 2, 0])
    assert np.isfinite(np.delete(out.ravel(), 4)).all()
    mean = 0.45
    gain = 1.0 / (1.0 - s * mean)
    expected = 0.05 + (0.7 * 0.3 * (1.0 + s * mean * gain) + t_d * mean * gain) * E_G / math.pi
    assert out[0, 0, 0] == pytest.approx(expected, rel=1e-12, abs=0)


def test_a_wavelength_with_no_valid_pixel_is_missing_everywhere() -> None:
    tables = hand_tables()
    rho = np.full((2, 2, 2), 0.3)
    rho[..., 1] = np.nan
    out = assemble_radiance(flat_block(rho, 60.0, tables.grid), tables).radiance_w_m2_sr_nm
    assert np.isfinite(out[..., 0]).all()
    assert np.isnan(out[..., 1]).all()


# -------------------------------------------------------------------------- transfer grid


def test_transfer_is_interpolated_onto_the_tables_grid() -> None:
    """Reflectance linear in wavelength is exact under linear interpolation."""
    fine = SpectralGrid.regular(500.0, 600.0, 5.0)
    coarse = SpectralGrid([500.0, 600.0])
    tables = analytic_tables(grid=fine)
    rho = np.array([0.2, 0.6]).reshape(1, 1, 2)
    out = assemble_radiance(flat_block(rho, 35.0, coarse), tables)
    direct = assemble_radiance(
        flat_block(np.linspace(0.2, 0.6, fine.size).reshape(1, 1, -1), 35.0, fine), tables
    )
    np.testing.assert_allclose(out.radiance_w_m2_sr_nm, direct.radiance_w_m2_sr_nm, rtol=1e-12)
    np.testing.assert_array_equal(out.wavelength_nm, fine.wavelength_nm)


def test_surface_leaving_radiance() -> None:
    tables = hand_tables()
    block = flat_block(uniform(0.5, (1, 1), 2), 60.0, tables.grid)
    np.testing.assert_allclose(surface_leaving_radiance(block, tables), 0.5 * E_G / math.pi)


# ----------------------------------------------------------------------------- refusals


def test_refuses_blocks_that_do_not_fit_together() -> None:
    tables = hand_tables()
    block = flat_block(uniform(0.3, (2, 2), 2), 60.0, tables.grid)
    with pytest.raises(AssemblyMismatchError, match="positive"):
        EnvironmentAccumulator(tables, (0, 3))
    accumulator = EnvironmentAccumulator(tables, (2, 4))
    with pytest.raises(AssemblyMismatchError, match="not been added"):
        accumulator.finalize()
    accumulator.add(block)
    with pytest.raises(AssemblyMismatchError, match="overlaps"):
        accumulator.add(block)
    with pytest.raises(AssemblyMismatchError, match="outside"):
        accumulator.add(dataclasses.replace(block, col_offset=3))
    other_grid = flat_block(uniform(0.3, (2, 2), 3), 60.0, SpectralGrid([500.0, 550.0, 600.0]))
    with pytest.raises(AssemblyMismatchError, match="one transfer grid"):
        accumulator.add(dataclasses.replace(other_grid, col_offset=2))
    with pytest.raises(AssemblyMismatchError, match="not been added"):
        accumulator.finalize()
    accumulator.add(dataclasses.replace(block, col_offset=2))
    environment = accumulator.finalize()
    with pytest.raises(AssemblyMismatchError, match="other tables"):
        assemble_block(block, hand_tables(s=0.3), environment)
    with pytest.raises(AssemblyMismatchError, match="transfer grid"):
        assemble_block(other_grid, tables, environment)
    with pytest.raises(AssemblyMismatchError, match="outside"):
        assemble_block(dataclasses.replace(block, row_offset=1), tables, environment)
    with pytest.raises(AssemblyMismatchError, match="offset"):
        assemble_radiance(dataclasses.replace(block, row_offset=1), tables)


def test_refuses_wrong_sky_bases_and_uncovered_grid() -> None:
    tables = hand_tables()
    two_bases = TransferBlock(
        wavelength_nm=[500.0, 600.0], k_dir=np.zeros((1, 1, 2)), k_sky=np.zeros((2, 1, 1, 2))
    )
    with pytest.raises(AssemblyMismatchError, match="2 sky bases"):
        assemble_radiance(two_bases, tables)
    short = flat_block(uniform(0.3, (1, 1), 2), 60.0, SpectralGrid([500.0, 590.0]))
    with pytest.raises(AssemblyMismatchError, match="does not cover"):
        assemble_radiance(short, tables)
    no_sky = dataclasses.replace(
        tables,
        sky_bases=(),
        sky_radiance_coeff_w_m2_sr_nm=np.zeros((0, 2)),
        two_way_sky_w_m2_sr_nm=np.zeros((0, 2)),
    )
    with pytest.raises(AssemblyMismatchError, match="isotropic"):
        assemble_radiance(flat_block(uniform(0.3, (1, 1), 2), 60.0, tables.grid), no_sky)


def test_refuses_unphysical_values() -> None:
    tables = hand_tables(s=0.5)
    with pytest.raises(UnphysicalEnvironmentError):
        assemble_radiance(flat_block(uniform(2.5, (1, 1), 2), 60.0, tables.grid), tables)
    with pytest.raises(InvalidTransferError, match="below"):
        assemble_radiance(flat_block(uniform(1e5, (1, 1), 2), 60.0, tables.grid), tables)


# ------------------------------------------------------------------------------ provenance


def test_provenance_states_approximation_solar_sky_and_gases() -> None:
    tables = analytic_tables()
    out = assemble_radiance(flat_block(uniform(0.3, (1, 1), GRID.size), 35.0, GRID), tables)
    record = out.provenance.to_dict()
    assert record["approximation"] == tables.approximation
    assert record["approximation"].startswith("single-scattering; estimated accuracy")
    assert record["solar_label"] == tables.solar_label
    assert record["solar_is_synthetic"] is True
    assert record["sky"] == [{"name": "isotropic", "spec": {}}]
    assert record["gas_absorption"] == "none: no gas absorption"
    assert record["environment"] == "scene mean"
    assert record["tables_sha256"] == [tables.content_hash()]
    stored = Provenance(
        renderer_name="test",
        renderer_version="1",
        input_documents_hash="sha256:" + "0" * 64,
        seed=1,
        extra={"assembly": record},
    )
    assert json.loads(stored.to_json())["extra"]["assembly"]["backend_name"] == tables.backend_name


def test_provenance_does_not_claim_no_gases_for_an_unknown_backend() -> None:
    out = assemble_radiance(
        flat_block(uniform(0.3, (1, 1), 2), 60.0, hand_tables().grid), hand_tables()
    )
    assert out.provenance.gas_absorption == "not stated by the tables"


def test_spectral_chunks_keep_the_least_favourable_accuracy_statement() -> None:
    blue, red = SpectralGrid([420.0, 550.0]), SpectralGrid([670.0, 2200.0])
    parts = [
        assemble_radiance(
            flat_block(uniform(0.3, (1, 1), 2), 35.0, grid), analytic_tables(grid=grid)
        ).provenance
        for grid in (red, blue)
    ]
    assert parts[0].approximation != parts[1].approximation
    # 420 nm: the largest optical depth, so the smallest transmittance.
    tables = analytic_tables(grid=blue)
    assert parts[1].min_transmittance == pytest.approx(
        tables.direct_irradiance_normal_w_m2_nm[0] / tables.solar_irradiance_toa_w_m2_nm[0],
        rel=1e-12,
        abs=0,
    )
    for ordered in (parts, parts[::-1]):
        combined = combine_provenance(ordered)
        assert combined.approximation == parts[1].approximation
        assert set(combined.tables_sha256) == {parts[0].tables_sha256[0], tables.content_hash()}
    assert combine_provenance([parts[0], parts[0]]) == parts[0]
    with pytest.raises(AssemblyMismatchError, match="solar_label"):
        combine_provenance([parts[0], dataclasses.replace(parts[1], solar_label="other")])
    with pytest.raises(AssemblyMismatchError, match="at least one"):
        combine_provenance([])


# ------------------------------------------------------------------------------- instrument


def test_uniform_field_through_assembly_and_instrument() -> None:
    """Transfer on a 5 nm grid, tables on 1 nm, two Gaussian bands. The oracle averages the
    closed form over each response with its own trapezoid sum; 1e-3 is the acceptance
    tolerance of the assembly."""
    grid = SpectralGrid.regular(500.0, 900.0, 1.0)
    transfer = SpectralGrid.regular(500.0, 900.0, 5.0)
    tables = analytic_tables(grid=grid)
    out = assemble_radiance(flat_block(uniform(0.3, (2, 2), transfer.size), 35.0, transfer), tables)
    bands = BandSet.from_gaussians(grid, centre_nm=[560.0, 840.0], fwhm_nm=[20.0, 40.0])
    measured = band_radiance(out.radiance_w_m2_sr_nm, grid, bands).mean_radiance_w_m2_sr_nm

    closed = tables.path_radiance_w_m2_sr_nm + (
        tables.transmittance_up + tables.transmittance_up_diffuse
    ) * 0.3 * tables.global_horizontal_irradiance_w_m2_nm() / (
        math.pi * (1.0 - 0.3 * tables.spherical_albedo)
    )
    for index, (centre, fwhm) in enumerate(((560.0, 20.0), (840.0, 40.0))):
        response = np.exp(-4.0 * math.log(2.0) * ((grid.wavelength_nm - centre) / fwhm) ** 2)
        expected = np.trapezoid(response * closed, grid.wavelength_nm) / np.trapezoid(
            response, grid.wavelength_nm
        )
        np.testing.assert_allclose(measured[..., index], expected, rtol=1e-3)
