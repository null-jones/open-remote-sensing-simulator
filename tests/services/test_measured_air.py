"""WP-1.4n: measured aerosol in a document, and air that follows the ground and the profile."""

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from tests.services.test_atmosphere_runs import FLAT, acquisition, resolve, spec
from tests.services.test_profiles import GRID, PROFILES, water_table

from orss.atmosphere.gas import profile_columns, standard_profile
from orss.atmosphere.gas.afgl import afgl_table
from orss.atmosphere.spec.models import AtmosphereSpec
from orss.core import SpectralGrid
from orss.errors import SpecValidationError
from orss.services.atmosphere import resolve_atmosphere
from orss.specs.hashing import INPUT_HASH, hashed_form

REPO = Path(__file__).parents[2]
BANDS = SpectralGrid([443.0, 560.0, 865.0, 1610.0, 2200.0])
CONTINENTAL = {
    "angstrom_exponent": 1.4,
    "single_scattering_albedo": 0.925,
    "asymmetry_parameter": 0.70,
}
TABLES = (
    "path_radiance_w_m2_sr_nm",
    "direct_irradiance_normal_w_m2_nm",
    "sky_radiance_coeff_w_m2_sr_nm",
    "transmittance_up_diffuse",
    "spherical_albedo",
)


@pytest.fixture(autouse=True)
def _environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ORSS_GAS_TABLE", raising=False)
    monkeypatch.setenv("ORSS_TABLE_CACHE", "off")
    monkeypatch.setenv("ORSS_ATMOSPHERE_WORKERS", "1")


def _at(*wavelengths: float) -> list[dict[str, float]]:
    """Measurements on the continental preset's own power law, 0.1 at 550 nm."""
    return [{"wavelength_nm": w, "aod": 0.1 * (w / 550.0) ** -1.4} for w in wavelengths]


@pytest.mark.parametrize(
    "measured",
    [
        CONTINENTAL | {"aod_550nm": 0.1},
        CONTINENTAL | {"aerosol_type": "continental"},
        CONTINENTAL | {"aod_measured": _at(500.0)},
        {k: v for k, v in CONTINENTAL.items() if k != "angstrom_exponent"}
        | {"aod_measured": _at(440.0, 675.0, 870.0, 1020.0)},
    ],
)
def test_wp14n_a_preset_s_own_numbers_give_the_preset_s_result(measured: dict[str, Any]) -> None:
    preset = resolve(spec(aod_550nm=0.1), BANDS).compute_tables()
    made = resolve(spec(**measured), BANDS).compute_tables()
    for field in TABLES:
        # rounding only: the depths are turned back into the same power law, and the fit of the
        # sky's shapes amplifies the last bit to some 2e-8 in its smallest coefficients
        assert getattr(made, field) == pytest.approx(getattr(preset, field), rel=1e-6, abs=0)


def test_wp14n_the_run_says_which_aerosol_it_used() -> None:
    setup = resolve(
        spec(aod_measured=_at(440.0, 870.0), single_scattering_albedo=0.9, asymmetry_parameter=0.6),
        BANDS,
    )
    (warning,) = [w for w in setup.warnings if w.path == "/model/single_scattering_albedo"]
    assert "measured at 440 to 870 nm, 0.1 at 550 nm" in warning.message
    assert "fitted Angstrom exponent 1.4 is used" in warning.message
    assert "asymmetry 0.6 at every wavelength" in warning.message
    assert not any(w.path == "/model/aerosol_type" for w in setup.warnings)


@pytest.mark.parametrize(
    ("model", "path", "says"),
    [
        ({"aod_measured": _at(500.0)}, "angstrom_exponent", "is required"),
        ({"angstrom_exponent": 1.0}, "single_scattering_albedo", "is required"),
        (
            CONTINENTAL | {"aod_measured": _at(440.0, 870.0)},
            "angstrom_exponent",
            "remove angstrom_exponent",
        ),
        (CONTINENTAL | {"aod_measured": _at(500.0), "aod_550nm": 0.2}, "aod_550nm", "not both"),
        (CONTINENTAL | {"aod_measured": _at(870.0, 440.0)}, "aod_measured", "must increase"),
        (CONTINENTAL | {"aerosol_type": "maritime"}, "aerosol_type", "contradicts"),
        (CONTINENTAL | {"single_scattering_albedo": 1.2}, "single_scattering_albedo", "1"),
        (CONTINENTAL | {"asymmetry_parameter": 0.99}, "asymmetry_parameter", "0.95"),
        (CONTINENTAL | {"aod_measured": _at(200.0)}, "aod_measured/0/wavelength_nm", "250"),
    ],
)
def test_wp14n_a_bad_or_contradicting_document_names_the_field(
    model: dict[str, Any], path: str, says: str
) -> None:
    with pytest.raises(ValueError) as caught:  # noqa: PT011 - the parts are asserted below
        spec(**model)
    text = str(caught.value)
    assert path.replace("/", ".") in text or f"/model/{path}" in text or path in text
    assert says in text


def test_wp14n_measured_optics_out_of_the_state_s_range_are_refused() -> None:
    steep = [{"wavelength_nm": 440.0, "aod": 1.0}, {"wavelength_nm": 870.0, "aod": 0.05}]
    with pytest.raises(SpecValidationError) as caught:
        resolve(spec(**(CONTINENTAL | {"angstrom_exponent": None}), aod_measured=steep), BANDS)
    (issue,) = caught.value.issues
    assert issue.path == "/model/aod_measured"
    assert "Angstrom exponent" in issue.message


def test_wp14n_a_written_document_reads_again_and_old_hashes_stay() -> None:
    measured = spec(**(CONTINENTAL | {"aod_measured": _at(500.0)}))
    for dump in (measured.model_dump(mode="json"), measured.model_dump(exclude_defaults=True)):
        assert AtmosphereSpec.model_validate(dump) == measured
    old = hashed_form(spec(), INPUT_HASH)["model"]
    assert old["aerosol_type"] == "continental"
    assert old["aod_550nm"] == 0.1
    new_fields = ("aod_measured", "angstrom_exponent", "single_scattering_albedo")
    assert not any(name in old for name in (*new_fields, "asymmetry_parameter"))
    assert hashed_form(measured, INPUT_HASH)["model"]["angstrom_exponent"] == 1.4


def test_wp14n_the_example_of_measured_air_resolves() -> None:
    text = (REPO / "examples" / "atmospheres" / "measured_aerosol.yaml").read_text("utf-8")
    assert "INVENTED" in text
    setup = resolve(AtmosphereSpec.model_validate(yaml.safe_load(text)), BANDS)
    assert setup.state.aod_measured is not None
    assert setup.state.aerosol_single_scattering_albedo == 0.93


# ----------------------------------------------------------- air that follows the ground


def _pressure(**model: Any) -> float:
    return resolve(spec(**model), BANDS).state.surface_pressure_hpa


@pytest.mark.parametrize("name", PROFILES[:-1])
def test_wp14n_surface_pressure_is_the_profile_s_at_the_ground(name: str) -> None:
    table = afgl_table(name)
    assert _pressure(profile=name) == table[0][0]
    # the tables' own levels at 0, 1 and 2 km, and halfway between them in ln p
    assert _pressure(profile=name, surface_elevation_m=2000.0) == pytest.approx(
        table[0][2], rel=1e-9, abs=0
    )
    assert _pressure(profile=name, surface_elevation_m=1500.0) == pytest.approx(
        math.sqrt(table[0][1] * table[0][2]), rel=1e-9, abs=0
    )
    assert _pressure(profile=name, surface_pressure_hpa=800.0) == 800.0


def test_wp14n_us_standard_pressure_is_unchanged() -> None:
    assert _pressure() == 1013.25
    assert _pressure(surface_elevation_m=0.0) == 1013.25
    # U.S. Standard Atmosphere 1976, Table I: 794.95 hPa at 2000 m (geometric)
    assert _pressure(surface_elevation_m=2000.0) == pytest.approx(795.01, rel=1e-4, abs=0)


def test_wp14n_ground_above_the_profile_s_range_is_refused() -> None:
    with pytest.raises(SpecValidationError) as caught:
        resolve(spec(profile="subarctic_winter", surface_elevation_m=8900.0), BANDS)
    (issue,) = caught.value.issues
    assert (issue.path, issue.value) == ("/model/surface_elevation_m", 8900.0)
    assert "300 to 1100" in issue.message


@pytest.mark.parametrize("elevation_m", [1000.0, 2000.0])
def test_wp14n_us_standard_loses_column_over_high_ground(elevation_m: float) -> None:
    pressure = _pressure(surface_elevation_m=elevation_m)
    water, ozone = profile_columns("us_standard_1976", surface_pressure_hpa=pressure)
    # the profile's water is 8e-3 exp(-z / 2 km) + 4e-6 in mole fraction: its column above z,
    # integrated here over its own pressures, against that above sea level
    sea = standard_profile()
    z = np.linspace(0.0, 30_000.0, 30_001)
    log_p = np.interp(z, sea.altitude_m, np.log(sea.pressure_hpa))
    fraction = 8e-3 * np.exp(-z / 2000.0) + 4e-6
    weight = fraction[:-1] * -np.diff(np.exp(log_p))
    share = weight[z[:-1] >= elevation_m - 1.0].sum() / weight.sum()
    assert water == pytest.approx(1.42 * share, rel=0.03, abs=0)
    assert water < 1.42 * 0.75
    assert 0.97 * 344 < ozone < 344
    assert profile_columns("us_standard_1976", surface_pressure_hpa=1013.25) == (1.42, 344.0)
    # and it is this column that a run uses
    setup = resolve(spec(surface_elevation_m=elevation_m), GRID, gas_table=water_table())
    line = setup.compute_tables().line_products.gas_absorption
    assert f"water vapour {water:.4g} cm (of the profile)" in line


def test_wp14n_a_cache_entry_of_fixed_columns_is_not_returned() -> None:
    setup = resolve_atmosphere(
        spec(surface_elevation_m=2000.0),
        acquisition=acquisition(),
        solar_1au=FLAT,
        grid=GRID,
        gas_table=water_table(),
    )
    assert setup.backend.version.endswith("+g2")
