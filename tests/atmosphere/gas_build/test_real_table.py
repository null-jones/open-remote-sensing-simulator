"""The real table and line lists, when they have been built here (``mise run build-gas-table``).

Run with ``uv run --extra gas-table pytest -m external tests/atmosphere/gas_build``. The table
and the lines are not in git, so these skip elsewhere.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from orss.atmosphere.gas import (
    AtmosphereProfile,
    cell_mean,
    cells_to_grid,
    layer_optical_depth,
    load_gas_table,
    standard_profile,
)
from orss.atmosphere.gas_build import engine
from orss.core import SpectralGrid

DATA = Path(__file__).parents[3] / "data" / "hitran"

pytestmark = [
    pytest.mark.external,
    pytest.mark.skipif(not (DATA / "gas_table.npz").is_file(), reason="no table built here"),
]


def test_the_absorption_bands_are_where_they_belong() -> None:
    table = load_gas_table(DATA / "gas_table.npz")
    profile = standard_profile(water_vapour_cm=2.9)
    optical = layer_optical_depth(table, profile)
    cells = cell_mean(optical, np.exp(-optical.optical_depth.sum(axis=0)))
    grid = SpectralGrid(np.arange(400.0, 2501.0, 10.0))
    values = cells_to_grid(table, cells, grid)

    def at(wavelength_nm: float) -> float:
        return float(values[int((wavelength_nm - 400) // 10)])

    # Loose physical bounds for one air mass at sea level, 10 nm bins (textbook depths, for
    # example Liou 2002, An Introduction to Atmospheric Radiation, chapter 3): the point is
    # that each band is present, deep where it should be, and the windows are clear.
    assert 0.4 < at(760) < 0.75
    assert at(750) > 0.97
    assert at(780) > 0.97
    assert 0.25 < at(940) < 0.65
    assert at(1130) < 0.55
    assert at(1400) < 0.1
    assert at(1900) < 0.1
    for window in (550, 670, 860, 1040, 1240, 1650, 2130):  # CH4 and H2O lie at 2200
        assert at(window) > 0.9, window


@pytest.mark.parametrize(("pressure_hpa", "temperature_k"), [(1013.25, 296.0), (200.0, 220.0)])
@pytest.mark.parametrize(
    ("gas", "low", "high", "fraction"),
    [("H2O", 10600.0, 10610.0, 0.03), ("O2", 13100.0, 13110.0, 0.0)],
)
def test_the_cross_sections_agree_with_hapi(
    tmp_path: Path,
    gas: str,
    low: float,
    high: float,
    fraction: float,
    pressure_hpa: float,
    temperature_k: float,
) -> None:
    """What the build stores, through ``SasktranEngine.cross_sections``, against another code
    reading the same lines: pressure units, self-broadening and the line-wing form all enter."""
    pytest.importorskip("sasktran2")
    nu, hapi = engine.hapi_cross_section(
        DATA, gas, low, high, 0.01, pressure_hpa, temperature_k, tmp_path, mole_fraction=fraction
    )
    built = engine.SasktranEngine(DATA, cia=False)
    state = (np.array([pressure_hpa]), np.array([temperature_k]), np.array([fraction]))
    ours = built.cross_sections(gas, nu, *state)[0]
    # The codes differ by their Voigt approximations only (measured: mean below 1e-5, median below
    # 8e-4, any point below 0.3 % of the peak); a pressure wrong by 1.3 % moves the median by 1.2 %.
    assert ours.mean() == pytest.approx(hapi.mean(), rel=1e-3, abs=0)
    assert np.median(np.abs(ours / hapi - 1)) < 2e-3
    assert np.abs(ours - hapi).max() < 0.01 * hapi.max()


# Band transmittances of the direct beam from ASTM G173-03 (air mass 1.5, 1.4164 cm of water,
# CO2 370 ppm; computed there with SMARTS 2.9.2): direct / extraterrestrial irradiance with the
# Rayleigh optical depth 0.008569 u^-4 (1 + 0.0113 u^-2 + 0.00013 u^-4) (Hansen and Travis
# 1974, u in micrometres) and an aerosol of 0.084 (u/0.5)^-a (a = 0.964 below 500 nm, 1.43
# above) divided out, then the plain mean of the standard's samples from the first wavelength to
# the last. Only these band values are kept here; the standard's table is not.
# (first nm, last nm, sample spacing nm, transmittance, tolerance). The tolerances cover the
# aerosol division (+-20 % of its depth moves a value by up to 0.015), SMARTS being a band model,
# and, for water, our missing continuum. CO2 1995-2020 nm is left out: see
# docs/science/physics/gas-table-build.md, "Open".
ASTM_G173_BANDS = [
    ("O2 A", 758, 771, 1, 0.682, 0.035),
    ("H2O 820", 810, 835, 1, 0.870, 0.02),
    ("H2O 940", 925, 965, 1, 0.466, 0.04),
    ("CO2 1610", 1598, 1612, 1, 0.936, 0.015),
    ("CH4 2300", 2290, 2350, 5, 0.831, 0.025),
]


def _cell_transmittance(water_vapour_cm: float, air_mass: float, **ppm: float):
    """Table transmittance of each cell for the standard profile, and the cell centres, nm."""
    table = load_gas_table(DATA / "gas_table.npz")
    base = standard_profile(water_vapour_cm=water_vapour_cm)
    fractions = dict(base.mole_fraction)
    default_ppm = {"CO2": 420.0, "CH4": 1.9}
    for gas, value in ppm.items():
        fractions[gas] = fractions[gas] * value / default_ppm[gas]
    profile = AtmosphereProfile(
        base.altitude_m, base.pressure_hpa, base.temperature_k, fractions, 0.0
    )
    optical = layer_optical_depth(table, profile)
    values = cell_mean(optical, np.exp(-air_mass * optical.optical_depth.sum(axis=0)))
    return values, 0.5 * (table.cell_edges_nm[:-1] + table.cell_edges_nm[1:])


@pytest.mark.parametrize(
    ("name", "first", "last", "step", "expected", "tolerance"), ASTM_G173_BANDS
)
def test_band_transmittance_against_astm_g173(
    name: str, first: int, last: int, step: int, expected: float, tolerance: float
) -> None:
    values, centre = _cell_transmittance(1.4164, 1.5, CO2=370.0, CH4=1.75)
    # Each sample of the standard stands for the 1 nm cells within half its spacing.
    samples = [values[np.abs(centre - x) < step / 2].mean() for x in range(first, last + 1, step)]
    assert np.mean(samples) == pytest.approx(expected, abs=tolerance), name


def test_water_band_transmittance_against_6s() -> None:
    """6S v4.1 (Vermote et al. 1997, IEEE TGRS 35, 675), water vapour only, 2.0 cm, sun at 30
    degrees and view at 45 (two-way air mass 2.569), mean over 812 to 822 nm: 0.728. The value
    was computed by this package's scientific reviewer and is not re-run here (6S is not in the
    repository). Tolerance: 6S's gas absorption is a band model, and we have no continuum."""
    table = load_gas_table(DATA / "gas_table.npz")
    base = standard_profile(water_vapour_cm=2.0)
    fractions = {
        gas: value if gas == "H2O" else value * 0.0 for gas, value in base.mole_fraction.items()
    }
    profile = AtmosphereProfile(
        base.altitude_m, base.pressure_hpa, base.temperature_k, fractions, 0.0
    )
    optical = layer_optical_depth(table, profile)
    air_mass = 1 / np.cos(np.radians(30.0)) + np.sqrt(2.0)
    values = cell_mean(optical, np.exp(-air_mass * optical.optical_depth.sum(axis=0)))
    low, high = table.cell_edges_nm[:-1], table.cell_edges_nm[1:]
    share = np.clip(np.minimum(high, 822.0) - np.maximum(low, 812.0), 0.0, 1.0)
    assert np.sum(values * share) / share.sum() == pytest.approx(0.728, abs=0.02)


def test_the_table_holds_the_chappuis_band() -> None:
    """300 Dobson units, ozone alone: a vertical optical depth of 0.0415 at 603 nm (the hand
    calculation is in test_ozone.py)."""
    table = load_gas_table(DATA / "gas_table.npz")
    if "O3" not in table.cross_section_cm2:
        pytest.skip("this table was built without the ozone file")
    base = standard_profile(ozone_du=300.0)
    fractions = {
        gas: value if gas == "O3" else value * 0.0 for gas, value in base.mole_fraction.items()
    }
    profile = AtmosphereProfile(
        base.altitude_m, base.pressure_hpa, base.temperature_k, fractions, 0.0
    )
    optical = layer_optical_depth(table, profile)
    values = cell_mean(optical, np.exp(-optical.optical_depth.sum(axis=0)))
    centre = 0.5 * (table.cell_edges_nm[:-1] + table.cell_edges_nm[1:])
    depth = -np.log(values[np.abs(centre - 603.0) < 0.25])
    assert depth == pytest.approx(0.0415, rel=0.015, abs=0)
