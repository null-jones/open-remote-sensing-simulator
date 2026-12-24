"""WP-1.9e: just below a table that starts at 399.5 nm, runs take the air as clear apart from
ozone, down to 384.5 nm, without a warning."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from orss.atmosphere.gas import GasTable, layer_columns, standard_profile
from orss.atmosphere.gas_build.cia import o2_cia_cross_section, read_cia
from orss.atmosphere.gas_tables import CLEAR_FROM_NM, covering, describe, stated_range_nm
from orss.core import SpectralGrid
from orss.instrument import band_set_from_spec
from orss.instrument.spec.models import SensorSpec
from orss.services.run.plan import _beyond_gas_table

from .synthetic import Line, build_table


def _table(start_nm: float = 399.5, n_cells: int = 3) -> GasTable:
    edges = start_nm + np.arange(n_cells + 1.0)
    centres = 1e7 / (edges[:-1] + 0.5)
    lines = {
        gas: [Line(float(centres[0]), 1e-22, 0.07, 0.4, 0.7, 100.0, 0.0, 18.0)]
        for gas in ("H2O", "O2", "O3")
    }
    return build_table(edges, [np.array([c]) for c in centres], [np.ones(1)] * n_cells, lines)


def _cells(table: GasTable, gas: str, low_nm: float, high_nm: float) -> np.ndarray:
    centre = 0.5 * (table.cell_edges_nm[:-1] + table.cell_edges_nm[1:])
    wanted = (centre > low_nm) & (centre < high_nm)
    return table.cross_section_cm2[gas][..., wanted[table.point_cell]]


def test_added_cells_down_to_the_stated_limit_hold_ozone_only() -> None:
    table = _table()
    wide = covering(table, SpectralGrid(np.arange(385.0, 402.0)))
    for gas in ("H2O", "O2"):
        assert np.all(_cells(wide, gas, CLEAR_FROM_NM, 399.5) == 0.0)
        np.testing.assert_array_equal(_cells(wide, gas, 399.5, 403.0), table.cross_section_cm2[gas])
    end = table.cross_section_cm2["O3"][..., :1]
    ozone = _cells(wide, "O3", CLEAR_FROM_NM, 399.5)
    assert ozone.shape[-1] == 15
    assert np.all(end > 0)
    np.testing.assert_array_equal(ozone, np.broadcast_to(end, ozone.shape))


def test_below_the_stated_limit_the_end_cell_is_still_held() -> None:
    table = _table()
    wide = covering(table, SpectralGrid(np.arange(380.0, 402.0)))
    below = _cells(wide, "H2O", 0.0, CLEAR_FROM_NM)
    assert below.shape[-1] > 0
    assert np.all(below == table.cross_section_cm2["H2O"][..., :1])
    assert np.all(below > 0)
    assert np.all(_cells(wide, "H2O", CLEAR_FROM_NM, 399.5) == 0.0)


def test_a_table_starting_elsewhere_is_not_cleared_below() -> None:
    table = _table(500.0)
    assert stated_range_nm(table) == (500.0, 503.0)
    wide = covering(table, SpectralGrid(np.arange(490.0, 502.0)))
    assert np.all(_cells(wide, "H2O", 0.0, 500.0) > 0)


def _warnings(centre_nm: float) -> list[str]:
    sensor = SensorSpec.model_validate(
        {
            "kind": "sensor",
            "schema_version": 0,
            "bands": {
                "type": "list",
                "items": [{"id": "b", "center_nm": centre_nm, "fwhm_nm": 10}],
            },
            "camera": {"type": "gsd", "gsd_m": 10.0, "swath_m": 100.0},
            "platform": {"altitude_m": 3000.0, "view_zenith_deg": 0.0, "view_azimuth_deg": 0.0},
            "detector": {"integration_time_s": 0.001},
            "optics": {"aperture_diameter_mm": 100.0, "transmission": 0.9},
        }
    )
    grid = SpectralGrid(np.arange(centre_nm - 15.0, centre_nm + 16.0))
    table = _table(n_cells=17)
    atmosphere = SimpleNamespace(backend=SimpleNamespace(gas_table=table))
    found = _beyond_gas_table(
        atmosphere,  # type: ignore[arg-type]
        grid,
        band_set_from_spec(sensor, grid),
        sensor,
    )
    return [i.message for i in found]


def test_the_band_at_400_nm_draws_no_warning_and_one_below_the_limit_does() -> None:
    # The band's response runs from 385 to 415 nm, inside 384.5 to 416.5.
    assert _warnings(400.0) == []
    (message,) = _warnings(390.0)
    assert "stated range 384.5 to 416.5 nm" in message
    assert "390 nm (" in message


def test_the_provenance_states_the_assumption_only_when_it_is_used() -> None:
    table = _table()
    backend = SimpleNamespace(water_vapour_cm=None, ozone_du=None, gas_profile="us_standard_1976")
    used = describe(table, backend, SpectralGrid(np.arange(385.0, 402.0)))  # type: ignore[arg-type]
    unused = describe(table, backend, SpectralGrid(np.arange(401.0, 403.0)))  # type: ignore[arg-type]
    assert "384.5 to 399.5 nm taken as clear apart from ozone" in used
    assert "NO2 is not included" in used
    assert "taken as clear" not in unused


DATA = Path(__file__).parents[3] / "data" / "hitran"


@pytest.mark.external
@pytest.mark.skipif(not (DATA / "O2-O2_2024.cia").is_file(), reason="no collision files here")
def test_the_collision_band_left_out_is_under_the_stated_effect() -> None:
    # What the runs ignore: O2-O2 absorption between 384.5 and 399.5 nm, sea level, on a 10 nm
    # band, down and up at 70 degrees zenith.
    columns = layer_columns(standard_profile().with_levels(np.arange(0.0, 60001.0, 500.0)))
    wavelength = np.arange(CLEAR_FROM_NM, 399.5, 0.05)
    air = read_cia(DATA / "O2-air_2024.cia")
    o2 = read_cia(DATA / "O2-O2_2024.cia")
    depth = sum(
        n * o2_cia_cross_section(air, o2, 1e7 / wavelength[::-1], p, t)[::-1]
        for n, p, t in zip(
            columns.gas_per_cm2["O2"],
            columns.pressure_hpa["O2"],
            columns.temperature_k["O2"],
            strict=True,
        )
    )
    lost = 1.0 - np.exp(-np.maximum(depth, 0.0) * (1.0 + 1.0 / np.cos(np.radians(70.0))))
    band = np.arange(375.0, 415.0, 0.5)[:, None]
    response = np.exp(-4 * np.log(2) * ((wavelength - band) / 10.0) ** 2)
    # The denominator is the whole Gaussian band, of which the range holds only a part.
    whole = 10.0 * np.sqrt(np.pi / (4 * np.log(2))) / 0.05
    assert np.max((response * lost).sum(axis=1) / whole) < 2e-4
