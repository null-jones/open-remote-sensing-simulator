"""WP-1.4m: the profile of an atmosphere document takes effect, through the service."""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from tests.atmosphere.gas.fascode_rfm import FASCODE
from tests.services.test_atmosphere_runs import FLAT, MU0, MUV, acquisition, resolve, spec

from orss.atmosphere.analytic import rayleigh_optical_depth
from orss.atmosphere.discrete_ordinates import default_backend
from orss.atmosphere.gas import GasTable, load_gas_table, profile_columns
from orss.atmosphere.gas.afgl import ALTITUDE_KM
from orss.core import SpectralGrid
from orss.errors import SpecValidationError
from orss.services.atmosphere import describe_air, resolve_atmosphere

PROFILES = (
    "tropical",
    "midlatitude_summer",
    "midlatitude_winter",
    "subarctic_summer",
    "subarctic_winter",
    "us_standard_1976",
)
# Sea level columns (cm, DU) as the guide states them.
WATER_CM = dict(zip(PROFILES, (4.11, 2.92, 0.85, 2.08, 0.42, 1.42), strict=True))
SIGMA_CM2 = 1.0e-24  # water cross-section of the absorbing cells, the same in every state
CENTRES_NM = np.arange(871.0, 1000.0, 2.0)
WET = (CENTRES_NM > 930.0) & (CENTRES_NM < 950.0)
GRID = SpectralGrid(CENTRES_NM)


@pytest.fixture(autouse=True)
def _environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ORSS_GAS_TABLE", raising=False)
    monkeypatch.setenv("ORSS_TABLE_CACHE", "off")
    monkeypatch.setenv("ORSS_ATMOSPHERE_WORKERS", "1")


def water_table(temperature_k: tuple[float, ...] = (170, 200, 230, 260, 295, 340)) -> GasTable:
    """2 nm cells from 870 nm, one point each; water absorbs from 930 to 950 nm. The pressure
    and water axes are those of the shipped table."""
    edges = np.arange(870.0, 1001.0, 2.0)
    cells = edges.size - 1
    centre = edges[:-1] + 1.0
    sigma = np.where((centre > 930) & (centre < 950), SIGMA_CM2, 0.0)
    pressure = np.array([0.3, 1.0, 10.0, 100.0, 500.0, 1100.0])
    water = np.array([0.0, 0.03, 0.08])
    return GasTable(
        cell_edges_nm=edges,
        point_cell=np.arange(cells),
        wavelength_nm=centre,
        weight=np.ones(cells),
        pressure_hpa=pressure,
        temperature_k=np.array(temperature_k, dtype=float),
        water_mole_fraction=water,
        cross_section_cm2={"H2O": np.broadcast_to(sigma, (3, 6, len(temperature_k), cells)).copy()},
        wavelength_medium="vacuum",
        provenance="constant cross-sections (test)",
        source_terms="none; invented",
    )


@pytest.mark.parametrize("name", PROFILES[:-1])
def test_wp14m_ac1_water_bands_follow_beer_lambert_for_the_column(name: str) -> None:
    table = water_table()
    setups = [resolve(spec(profile=p), GRID, gas_table=table) for p in ("us_standard_1976", name)]
    standard, other = (s.compute_tables() for s in setups)
    # molecules of water per cm2 in w cm of precipitable water: w g/cm2 / (18.015 g/mol) * N_A
    molecules = (WATER_CM[name] - WATER_CM["us_standard_1976"]) * 6.02214076e23 / 18.01528
    cross_section = table.cross_section_cm2["H2O"][0, 0, 0, WET]
    # the profiles also have their own sea-level pressure, which moves molecular scattering
    pressures = [s.state.surface_pressure_hpa for s in setups]
    low, high = (rayleigh_optical_depth(CENTRES_NM[WET], p) for p in pressures)
    ratio = np.exp(-(cross_section * molecules + high - low) * (1 / MU0 + 1 / MUV))
    assert abs(math.log(ratio[0])) > 0.02  # the columns do differ
    measured = other.two_way_direct_w_m2_nm[WET] / standard.two_way_direct_w_m2_nm[WET]
    # 1e-4: splitting the layers at the solver's levels moves the water column by a few 1e-5
    assert measured == pytest.approx(ratio, rel=1e-4, abs=0)
    # outside the band, at one surface pressure, nothing but rounding and layering differs
    standard, other = (
        resolve(
            spec(profile=p, surface_pressure_hpa=1013.25), GRID, gas_table=table
        ).compute_tables()
        for p in ("us_standard_1976", name)
    )
    for field in (
        "path_radiance_w_m2_sr_nm",
        "direct_irradiance_normal_w_m2_nm",
        "transmittance_up",
        "two_way_direct_w_m2_nm",
        "spherical_albedo",
    ):
        assert getattr(other, field)[~WET] == pytest.approx(
            getattr(standard, field)[~WET], rel=1e-3, abs=0
        )


def test_wp14m_ac3_a_column_in_the_document_wins_and_us_standard_is_unchanged() -> None:
    table = water_table()
    # A us_standard backend, as runs made before: no profile given to it.
    before = default_backend(FLAT, gas_table=table, water_vapour_cm=2.5, ozone_du=300.0, workers=1)
    assert "+p" not in before.version
    setup = resolve(spec(water_vapour_cm=2.5, ozone_du=300.0), GRID, gas_table=table)
    assert setup.backend.version == before.version
    old = before.compute(setup.state, setup.geometry, GRID)
    new = setup.compute_tables()
    for field in ("path_radiance_w_m2_sr_nm", "two_way_direct_w_m2_nm"):
        assert np.array_equal(getattr(old, field), getattr(new, field))
    # the same column in another profile absorbs the same (constant cross-section)
    tropical = resolve(
        spec(profile="tropical", water_vapour_cm=2.5, surface_pressure_hpa=1013.25),
        GRID,
        gas_table=table,
    )
    assert tropical.compute_tables().two_way_direct_w_m2_nm == pytest.approx(
        new.two_way_direct_w_m2_nm, rel=1e-4, abs=0
    )


def test_wp14m_ac3_without_a_gas_table_every_profile_is_identical() -> None:
    reference = None
    for name in PROFILES:
        setup = resolve(spec(profile=name, surface_pressure_hpa=1013.25), GRID)
        tables = setup.compute_tables()
        if reference is None:
            reference = tables
        for field in ("path_radiance_w_m2_sr_nm", "direct_irradiance_normal_w_m2_nm"):
            assert np.array_equal(getattr(tables, field), getattr(reference, field))
        (warning,) = [w for w in setup.warnings if w.path == "/model/profile"]
        assert "of the profile only the surface pressure is used" in warning.message
        assert warning.code.value == "not_honoured"


def _ground(profile: str, elevation_m: float, **model: float) -> object:
    return spec(profile=profile, surface_elevation_m=elevation_m, **model)


@pytest.mark.parametrize("elevation_m", [0.0, 1500.0, 3000.0])
@pytest.mark.parametrize("name", PROFILES)
def test_wp14m_ac2_every_profile_fits_the_table_up_to_3000_m(name: str, elevation_m: float) -> None:
    """resolve_atmosphere itself checks every layer against the table before any render; the
    table's axes are those of the shipped one. Sun 70 and view 60 degrees change nothing in
    the layers, and are accepted too."""
    steep = replace(acquisition(), solar_zenith_deg=70.0, view_zenith_deg=60.0)
    setup = resolve_atmosphere(
        _ground(name, elevation_m),
        acquisition=steep,
        solar_1au=FLAT,
        grid=GRID,
        gas_table=water_table(),
    )
    assert setup.gas_table is not None


@pytest.mark.external
@pytest.mark.parametrize("elevation_m", [-500.0, 0.0, 3000.0])
@pytest.mark.parametrize("name", PROFILES)
def test_wp14m_ac2_every_profile_fits_the_shipped_table(name: str, elevation_m: float) -> None:
    path = Path(__file__).parents[2] / "data" / "hitran" / "gas_table.npz"
    if not path.exists():
        pytest.skip("no gas table")
    setup = resolve(
        _ground(name, elevation_m),
        SpectralGrid([705.0, 725.0, 940.0]),
        gas_table=load_gas_table(path),
    )
    assert setup.gas_table is not None


@pytest.mark.parametrize("name", ["tropical", "us_standard_1976"])
def test_wp14m_ac2_too_much_water_is_refused_with_field_value_and_range(name: str) -> None:
    table = water_table()
    with pytest.raises(SpecValidationError) as caught:
        resolve(_ground(name, 3000.0, water_vapour_cm=10.0), GRID, gas_table=table)
    (issue,) = caught.value.issues
    assert (issue.document, issue.path, issue.value) == (
        "atmosphere",
        "/model/water_vapour_cm",
        10.0,
    )
    assert "valid range is 0 to " in issue.message
    limit = float(issue.message.split("valid range is 0 to ")[1].split(" cm")[0])
    assert 2.0 < limit < 10.0
    resolve(_ground(name, 3000.0, water_vapour_cm=limit), GRID, gas_table=table)


def test_wp14m_ac2_a_table_too_narrow_for_the_air_names_the_profile() -> None:
    table = water_table((200.0, 230.0, 260.0, 280.0, 285.0, 290.0))
    with pytest.raises(SpecValidationError) as caught:
        resolve(spec(profile="tropical"), GRID, gas_table=table)
    (issue,) = caught.value.issues
    assert (issue.path, issue.value) == ("/model/profile", "tropical")
    assert "outside the table's [200, 290]" in issue.message


def test_wp14m_ac4_provenance_and_warnings_state_the_profile_and_columns() -> None:
    setup = resolve(spec(profile="tropical", ozone_du=250.0), GRID, gas_table=water_table())
    line = setup.compute_tables().line_products.gas_absorption
    assert "AFGL tropical" in line
    assert "water vapour 4.11 cm (of the profile)" in line
    assert "ozone 250 DU (from the document)" in line
    assert not any("US Standard 1976 atmosphere, not of" in w.message for w in setup.warnings)
    standard = resolve(spec(), GRID, gas_table=water_table()).compute_tables()
    assert "US Standard 1976 temperatures" in standard.line_products.gas_absorption


def test_wp14m_ac4_the_air_line_of_a_check() -> None:
    model = spec(profile="midlatitude_winter").model
    line = describe_air(model, 1018.0)
    assert "profile midlatitude_winter" in line
    assert "water vapour 0.85 cm (of the profile)" in line
    assert "ozone 377 DU (of the profile)" in line
    water, _ = profile_columns("midlatitude_winter", surface_pressure_hpa=800.0)
    assert f"water vapour {water:.3g} cm" in describe_air(model, 800.0)
    assert "less over high ground" in describe_air(model, None)


def test_wp14m_ac4_the_schema_says_what_the_profile_does() -> None:
    from orss.atmosphere.spec.models import StandardProfileAtmosphere

    fields = StandardProfileAtmosphere.model_fields
    assert "It sets the surface pressure where none is given" in (
        fields["profile"].description or ""
    )
    assert "4.11 tropical" in (fields["water_vapour_cm"].description or "")
    assert "277 tropical" in (fields["ozone_du"].description or "")


def test_wp14m_ac5_a_cache_never_returns_another_profiles_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ORSS_TABLE_CACHE", str(tmp_path / "cache"))
    table = water_table()
    # tables as a version before this one stored them for a tropical document: the gases of
    # the US Standard atmosphere, under a key without any profile
    standard = resolve(spec(), GRID, gas_table=table)
    stale = standard.compute_tables()
    tropical = resolve(spec(profile="tropical"), GRID, gas_table=table)
    assert not tropical.tables_are_cached()
    made = tropical.compute_tables()
    assert not np.allclose(made.two_way_direct_w_m2_nm[WET], stale.two_way_direct_w_m2_nm[WET])
    assert tropical.tables_are_cached()
    again = tropical.compute_tables()
    assert np.array_equal(again.two_way_direct_w_m2_nm, made.two_way_direct_w_m2_nm)
    versions = {standard.backend.version, tropical.backend.version}
    assert len(versions) == 2


def test_wp14n_absorption_is_the_sum_over_the_profile_s_layers() -> None:
    """A cross-section that depends on pressure and temperature, against a sum over the layers
    of table 1a written out here (from the second transcription)."""
    s0, p_exponent, t_slope = 1.0e-24, 0.7, 0.012

    def sigma(p_hpa: np.ndarray, t_k: np.ndarray) -> np.ndarray:
        return s0 * (p_hpa / 500.0) ** p_exponent * np.exp(t_slope * (t_k - 250.0))

    table = water_table()
    p_nodes, t_nodes = table.pressure_hpa, table.temperature_k
    # ln sigma is linear in ln p and in T, which the table's interpolation reproduces exactly
    values = np.where(
        table.cross_section_cm2["H2O"] > 0,
        sigma(p_nodes[:, np.newaxis], t_nodes[np.newaxis, :])[np.newaxis, :, :, np.newaxis],
        0.0,
    )
    table = replace(table, cross_section_cm2={"H2O": values})

    column_cm = 2.0
    p, t, x, _ = (np.array(c.split(), dtype=np.float64) for c in FASCODE["tropical"])
    x = x * 1e-6
    z = np.array(ALTITUDE_KM, dtype=np.float64) * 1e3
    gravity = 9.80665 * (6356766.0 / (6356766.0 + 0.5 * (z[:-1] + z[1:]))) ** 2
    scale = 1.0
    for _ in range(8):  # the factor on x that gives the column (moist air weighs less)
        mean = scale * 0.5 * (x[:-1] + x[1:])
        molar = 0.0289644 * (1 - mean) + 0.01801528 * mean
        water = -np.diff(p) * 100.0 / (gravity * molar) * 6.02214076e23 * 1e-4 * mean
        scale *= column_cm * 6.02214076e23 / 18.01528 / water.sum()
    # absorber-weighted mean pressure and temperature of each layer, x and T linear in p
    weight = (2 * x[:-1] + x[1:]) / (3 * (x[:-1] + x[1:]))
    p_mean = weight * p[:-1] + (1 - weight) * p[1:]
    t_mean = weight * t[:-1] + (1 - weight) * t[1:]
    tau = float(water @ sigma(p_mean, t_mean))

    dry, wet = (
        resolve(spec(profile="tropical", water_vapour_cm=w), GRID, gas_table=table).compute_tables()
        for w in (0.0, column_cm)
    )
    ratio = wet.two_way_direct_w_m2_nm[WET] / dry.two_way_direct_w_m2_nm[WET]
    measured = -np.log(ratio) / (1 / MU0 + 1 / MUV)
    assert tau > 0.05
    # 5e-3: the two transcriptions round the mixing ratios to 3 digits, and the solver's layer
    # boundaries split some of the table's layers
    assert measured == pytest.approx(tau, rel=5e-3, abs=0)
