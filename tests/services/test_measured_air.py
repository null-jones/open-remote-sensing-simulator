"""WP-1.4n: measured aerosol in a document, and air that follows the ground and the profile."""

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from tests.atmosphere.gas.fascode_rfm import FASCODE
from tests.services.test_atmosphere_runs import FLAT, acquisition, resolve, spec
from tests.services.test_profiles import GRID, PROFILES, water_table

from orss.atmosphere.gas import profile_columns, saturation_vapour_pressure_hpa
from orss.atmosphere.gas.afgl import ALTITUDE_KM, afgl_table
from orss.atmosphere.spec.models import AtmosphereSpec
from orss.core import SpectralGrid
from orss.errors import SpecValidationError
from orss.services.atmosphere import resolve_atmosphere
from orss.services.run.plan import _held_aerosol_optics
from orss.services.specs.documents import load_text
from orss.services.specs.presets import load_preset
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
    # U.S. Standard Atmosphere 1976: 795.01 hPa at 2000 m geometric height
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
    # table 1f (second transcription) above the ground, integrated here over its own
    # pressures, against that above sea level
    p, _, fraction, _ = (np.array(c.split(), dtype=float) for c in FASCODE["us_standard_1976"])
    z = np.linspace(0.0, 30_000.0, 30_001)
    height = np.array(ALTITUDE_KM) * 1e3
    pressures = np.exp(np.interp(z, height, np.log(p)))
    x = np.interp(pressures, p[::-1], fraction[::-1])
    weight = 0.5 * (x[:-1] + x[1:]) * -np.diff(pressures)
    share = weight[z[:-1] >= elevation_m - 1.0].sum() / weight.sum()
    assert water == pytest.approx(1.42 * share, rel=0.01, abs=0)
    assert water == pytest.approx({1000.0: 0.92, 2000.0: 0.569}[elevation_m], rel=0.01, abs=0)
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


@pytest.mark.parametrize(
    ("name", "limit_cm"),
    [
        # sea-level saturation limits found in review, over liquid water
        ("tropical", 5.48),
        ("midlatitude_summer", 3.86),
        ("subarctic_summer", 2.80),
        ("midlatitude_winter", 1.11),
        ("subarctic_winter", 0.52),
    ],
)
def test_wp14n_water_above_saturation_is_warned_with_the_largest_column(
    name: str, limit_cm: float
) -> None:
    def warnings(column_cm: float) -> list[str]:
        setup = resolve(
            spec(profile=name, water_vapour_cm=column_cm), GRID, gas_table=water_table()
        )
        return [w.message for w in setup.warnings if "relative humidity" in w.message]

    assert warnings(0.98 * limit_cm) == []
    (message,) = warnings(1.05 * limit_cm)
    found = re.search(r"stays below 100 % is ([0-9.]+) cm", message)
    assert found is not None
    largest = float(found.group(1))
    assert largest == pytest.approx(limit_cm, rel=0.02, abs=0)
    # also from far above saturation, where the column and the humidity are less proportional
    (far,) = warnings(10.0)
    again = re.search(r"stays below 100 % is ([0-9.]+) cm", far)
    assert again is not None
    assert float(again.group(1)) == pytest.approx(largest, abs=0.011)  # both floored to 0.01
    assert warnings(largest) == []


@pytest.mark.parametrize(
    ("temperature_k", "pressure_hpa"),
    # IAPWS-IF97 saturation pressures at 0.01, 20 and 30 degrees C
    [(273.16, 6.11657), (293.15, 23.393), (303.15, 42.470)],
)
def test_wp14n_saturation_pressure_of_water(temperature_k: float, pressure_hpa: float) -> None:
    assert float(saturation_vapour_pressure_hpa(temperature_k)) == pytest.approx(
        pressure_hpa, rel=1e-3, abs=0
    )


DUST = [
    {"wavelength_nm": w, "value": v}
    for w, v in ((440.0, 0.89), (675.0, 0.95), (870.0, 0.96), (1020.0, 0.965))
]


def test_wp14n_a_spectrum_is_stated_in_the_run_s_account_and_the_document_reads_again() -> None:
    document = spec(
        aod_measured=_at(440.0, 870.0), single_scattering_albedo=DUST, asymmetry_parameter=0.7
    )
    setup = resolve(document, BANDS)
    (warning,) = [w for w in setup.warnings if w.path == "/model/single_scattering_albedo"]
    assert "0.89 at 440 nm, 0.95 at 675 nm, 0.96 at 870 nm, 0.965 at 1020 nm" in warning.message
    assert "held at the nearest outside" in warning.message
    assert setup.state.ssa_spectrum == tuple((p["wavelength_nm"], p["value"]) for p in DUST)
    assert AtmosphereSpec.model_validate(document.model_dump(mode="json")) == document
    assert (
        hashed_form(document, INPUT_HASH)["model"]["single_scattering_albedo"][0]["value"] == 0.89
    )


@pytest.mark.parametrize(
    ("points", "path", "says"),
    [
        (DUST[:1], "single_scattering_albedo", "write single_scattering_albedo: 0.93"),
        (DUST[::-1], "single_scattering_albedo", "must increase"),
        ([DUST[0], {"wavelength_nm": 870.0, "value": 1.2}], "single_scattering_albedo/1/value",
         "between 0 and 1"),
    ],
)  # fmt: skip
def test_wp14n_a_bad_spectrum_says_what_to_write(
    points: list[dict[str, float]], path: str, says: str
) -> None:
    document = {
        "kind": "atmosphere",
        "schema_version": 0,
        "model": {
            "type": "standard_profile",
            "profile": "us_standard_1976",
            **CONTINENTAL,
            "single_scattering_albedo": points,
        },
    }
    with pytest.raises(SpecValidationError) as caught:
        load_text(json.dumps(document), text_format="json", kind="atmosphere")
    (issue,) = caught.value.issues
    assert issue.path == f"/model/{path}"
    assert says in issue.message


def test_wp14n_the_single_scattering_atmosphere_refuses_a_spectrum() -> None:
    document = spec(**(CONTINENTAL | {"single_scattering_albedo": DUST}))
    with pytest.raises(SpecValidationError, match="one number for every wavelength"):
        resolve_atmosphere(
            document,
            acquisition=acquisition(),
            solar_1au=FLAT,
            grid=BANDS,
            method="single_scattering",
        )


def test_wp14n_bands_outside_the_measured_wavelengths_are_named() -> None:
    air = {
        "kind": "atmosphere",
        "schema_version": 0,
        "model": {
            "type": "standard_profile",
            "profile": "us_standard_1976",
            **CONTINENTAL,
            "single_scattering_albedo": DUST,
        },
    }
    sensor = load_preset("sensor", "sentinel2a_msi")
    setup = resolve(spec(**{k: v for k, v in air["model"].items() if k != "type"}), BANDS)
    (issue,) = _held_aerosol_optics(setup, sensor)
    assert issue.path == "/model/single_scattering_albedo"
    assert "given from 440 to 1020 nm" in issue.message
    assert "1613.7" in issue.message or "1610" in issue.message
    assert "665" not in issue.message
