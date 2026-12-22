"""The real table and line lists, when they have been built here (``mise run build-gas-table``).

Run with ``uv run --extra gas-table pytest -m external tests/atmosphere/gas_build``. The table
and the lines are not in git, so these skip elsewhere.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from orss.atmosphere.gas import (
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
