"""WP-1.9a: the table format, its validation, run-grid averaging and argument checks."""

import json

import numpy as np
import pytest

from orss.atmosphere.gas import (
    AtmosphereProfile,
    assembly_products,
    cell_mean,
    cell_solar_irradiance,
    cells_to_grid,
    cross_sections,
    direct_beam,
    layer_optical_depth,
    load_gas_table,
    save_gas_table,
    standard_profile,
)
from orss.atmosphere.solar_irradiance import solar_irradiance_from_arrays
from orss.core import SpectralGrid
from orss.errors import (
    InvalidGasArgumentError,
    InvalidGasProfileError,
    InvalidGasTableError,
    OutsideGasTableError,
)

EDGES = [1998.0, 2000.0, 2004.0]


@pytest.fixture
def make(syn):
    line = syn.Line(5000.0, 1e-22, 0.07, 0.35, 0.7, 500.0, 0.0, 44.0)

    def build(**overrides):
        points = [[1e7 / 1999.0], [1e7 / 2001.0, 1e7 / 2003.0]]
        return syn.build_table(
            EDGES, points, [[1.0], [0.25, 0.75]], {"CO2": [line], "H2O": [line]}, **overrides
        )

    return build


def test_save_and_load_round_trip(make, tmp_path):
    table = make()
    checksum = save_gas_table(table, tmp_path / "gas.npz")
    assert len(checksum) == 64
    loaded = load_gas_table(tmp_path / "gas.npz")
    assert table.content_sha256 == checksum
    assert loaded.content_sha256 == checksum
    assert make(provenance="other").content_sha256 != checksum
    assert loaded.wavelength_medium == "vacuum"
    assert loaded.absent == ("H2O continuum",)
    assert loaded.n_cells == 2
    assert loaded.n_points == 3
    np.testing.assert_array_equal(loaded.weight, table.weight)
    for gas in ("CO2", "H2O"):  # stored in single precision
        np.testing.assert_allclose(
            loaded.cross_section_cm2[gas], table.cross_section_cm2[gas], rtol=1e-6
        )


def test_the_line_wing_form_is_stored_and_checksummed(make, tmp_path):
    path = tmp_path / "gas.npz"
    save_gas_table(make(water_line_wings="cut_25cm_minus_pedestal"), path)
    assert load_gas_table(path).water_line_wings == "cut_25cm_minus_pedestal"
    with np.load(path) as data:
        meta = json.loads(str(data["metadata"][()]))
    rewrite(path, metadata=np.array(json.dumps({**meta, "water_line_wings": "cut_25cm"})))
    with pytest.raises(InvalidGasTableError, match="checksum"):
        load_gas_table(path)
    assert make().water_line_wings == "unrecorded"


def rewrite(path, **changes):
    with np.load(path) as data:
        entries = {k: data[k] for k in data.files}
    entries.update(changes)
    np.savez(path, **entries)


def test_damaged_or_foreign_files_are_refused(make, tmp_path):
    path = tmp_path / "gas.npz"
    save_gas_table(make(), path)
    raw = path.read_bytes()

    path.write_bytes(raw[: len(raw) // 2])
    with pytest.raises(InvalidGasTableError, match="cannot read"):
        load_gas_table(path)

    path.write_bytes(raw)
    rewrite(path, weight=np.array([1.0, 0.5, 0.5]))
    with pytest.raises(InvalidGasTableError, match="checksum"):
        load_gas_table(path)

    path.write_bytes(raw)
    with np.load(path) as data:
        meta = json.loads(str(data["metadata"][()]))
    rewrite(path, metadata=np.array(json.dumps({**meta, "version": 2})))
    with pytest.raises(InvalidGasTableError, match="version 2"):
        load_gas_table(path)

    np.savez(path, other=np.zeros(2))
    with pytest.raises(InvalidGasTableError, match="cannot read"):
        load_gas_table(path)
    with pytest.raises(InvalidGasTableError, match="cannot read"):
        load_gas_table(tmp_path / "absent.npz")
    with pytest.raises(InvalidGasTableError, match="cannot write"):
        save_gas_table(make(), tmp_path / "no-such-dir" / "gas.npz")


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"weight": [1.0, 0.5, 0.6]}, "sum to 1"),
        ({"weight": [1.0, -0.5, 1.5]}, ">= 0"),
        ({"point_cell": [0, 0, 0]}, "covering every cell"),
        ({"point_cell": [1, 0, 1]}, "non-decreasing"),
        ({"wavelength_nm": [2001.0, 2001.0, 2003.0]}, "inside its cell"),
        ({"cell_edges_nm": [2004.0, 2000.0, 1998.0]}, "strictly increasing"),
        ({"pressure_hpa": [1.0, 2.0, 3.0]}, "at least 4"),
        ({"temperature_k": [200.0, 250.0, 300.0]}, "at least 4"),
        ({"water_mole_fraction": [0.01, 0.02, 0.04, 0.06]}, "start at 0"),
        ({"wavelength_medium": "water"}, "vacuum"),
        ({"provenance": " "}, "provenance"),
        ({"source_terms": ""}, "source_terms"),
        ({"absent": (1,)}, "absent"),
        ({"cross_section_cm2": {}}, "at least one gas"),
        ({"cross_section_cm2": {"XY": np.zeros(1)}}, "unknown gas"),
        ({"cross_section_cm2": {"CO2": np.zeros((2, 2, 3))}}, "shape"),
        ({"cross_section_cm2": {"CO2": np.full((30, 11, 3), 1e-3)}}, "cm2 per molecule"),
        ({"cross_section_cm2": {"CO2": np.full((30, 11, 3), np.nan)}}, "finite"),
        ({"weight": ["a", "b", "c"]}, "real numbers"),
        ({"water_line_wings": "continuum"}, "water_line_wings"),
    ],
)
def test_invalid_tables_are_refused(make, overrides, message):
    with pytest.raises(InvalidGasTableError, match=message):
        make(**overrides)


def test_states_outside_the_table_are_refused(make):
    table = make()
    for arguments, message in (
        (("CO2", 1200.0, 250.0), "pressure"),
        (("CO2", 500.0, 120.0), "temperature"),
        (("H2O", 500.0, 250.0, 0.2), "water mole fraction"),
    ):
        with pytest.raises(OutsideGasTableError, match=message):
            cross_sections(table, *arguments)
    for arguments in (("O3", 500.0, 250.0), ("CO2", -1.0, 250.0), ("CO2", np.nan, 250.0)):
        with pytest.raises(InvalidGasArgumentError):
            cross_sections(table, *arguments)


def test_water_above_the_nodes_is_accepted_without_self_broadening(make, syn):
    table = make()
    single = syn.build_table(
        EDGES, [[1e7 / 1999.0], [1e7 / 2001.0]], [[1.0], [1.0]],
        {"H2O": []}, water_mole_fraction=[0.0],
        cross_section_cm2={"H2O": np.full((1, 30, 11, 2), 1e-22)},
    )  # fmt: skip
    assert cross_sections(single, "H2O", 500.0, 250.0, 0.3) == pytest.approx(1e-22, rel=1e-9, abs=0)
    assert table.water_mole_fraction.size == 4


def test_cell_means_reach_the_run_grid_by_overlap(make):
    table = make()
    values = np.array([0.2, 0.8])
    grid = SpectralGrid([1998.0, 2000.0, 2002.0, 2004.0])
    # bins: [1998, 1999], [1999, 2001], [2001, 2003], [2003, 2004]
    np.testing.assert_allclose(cells_to_grid(table, values, grid), [0.2, 0.5, 0.8, 0.8])
    # An uneven bin [1998.75, 2001.75]: 1.25 nm of the first cell and 1.75 nm of the second.
    uneven = cells_to_grid(table, values, SpectralGrid([1998.0, 1999.5, 2004.0]))
    assert uneven[1] == pytest.approx((1.25 * 0.2 + 1.75 * 0.8) / 3.0, rel=1e-12, abs=0)
    both = cells_to_grid(table, np.stack([values, 2 * values]), grid)
    assert both.shape == (2, 4)
    for bad in (SpectralGrid([1997.0, 1999.0]), SpectralGrid([2000.0, 2005.0])):
        with pytest.raises(InvalidGasArgumentError, match="covers"):
            cells_to_grid(table, values, bad)
    with pytest.raises(InvalidGasArgumentError, match="2 cells"):
        cells_to_grid(table, [1.0], grid)
    with pytest.raises(InvalidGasArgumentError, match="3 points"):
        cell_mean(table, [1.0, 2.0])


def test_solar_irradiance_of_each_cell(make):
    # A linear spectrum: the mean over a cell is its value at the cell's centre.
    solar = solar_irradiance_from_arrays([1990.0, 2010.0], [1.0, 3.0], label="linear (test)")
    np.testing.assert_allclose(cell_solar_irradiance(make(), solar), [1.9, 2.2], rtol=1e-12)


def test_layer_and_beam_arguments(make):
    table = make()
    profile = standard_profile()
    for levels in ([0.0], [100.0, 200.0], [0.0, -1.0], [[0.0, 1.0]]):
        with pytest.raises(InvalidGasArgumentError):
            layer_optical_depth(table, profile, levels)
    depth = layer_optical_depth(table, profile, [0.0, 3000.0, 80000.0])
    np.testing.assert_allclose(depth.below(9e9), depth.optical_depth.sum(axis=0))
    with pytest.raises(InvalidGasArgumentError, match="boundaries"):
        depth.below(1000.0)
    ok = {"cos_solar_zenith": 0.5, "cos_view_zenith": 1.0}
    with pytest.raises(InvalidGasArgumentError, match="cos_solar"):
        direct_beam(depth, [1.0, 1.0], cos_solar_zenith=0.0, cos_view_zenith=1.0)
    with pytest.raises(InvalidGasArgumentError, match="shape"):
        direct_beam(depth, [1.0], **ok)
    with pytest.raises(InvalidGasArgumentError, match="below_sensor"):
        direct_beam(depth, [1.0, 1.0], sensor_altitude_m=3000.0, other_optical_depth=0.1, **ok)
    inside = direct_beam(
        depth, [1.0, 1.0], sensor_altitude_m=3000.0, other_optical_depth=0.1,
        other_optical_depth_below_sensor=0.0, **ok,
    )  # fmt: skip
    np.testing.assert_allclose(
        inside.transmittance_up, cell_mean(table, np.exp(-depth.below(3000.0)))
    )


def test_gases_without_data_are_ignored(make):
    profile = AtmosphereProfile(
        [0.0, 1000.0], [900.0, 800.0], [280.0, 270.0], {"O2": [0.2, 0.2], "CO2": [0.0, 0.0]}
    )
    assert layer_optical_depth(make(), profile).optical_depth.max() == 0.0


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (([0.0], [1000.0], [280.0], {}), "at least 2"),
        (([1.0, 2.0], [900.0, 800.0], [280.0, 280.0], {}), "start at 0"),
        (([0.0, 2.0], [800.0, 900.0], [280.0, 280.0], {}), "decrease"),
        (([0.0, 2.0], [900.0, 800.0], [0.0, 280.0], {}), "temperature"),
        (([0.0, 2.0], [900.0, np.nan], [280.0, 280.0], {}), "finite"),
        (([0.0, 2.0], [900.0, 800.0], [280.0, 280.0], {"Ar": [0, 0]}), "unknown gas"),
        (([0.0, 2.0], [900.0, 800.0], [280.0, 280.0], {"CO2": [0.1, 2.0]}), "in \\[0, 1\\]"),
    ],
)
def test_invalid_profiles_are_refused(arguments, message):
    with pytest.raises(InvalidGasProfileError, match=message):
        AtmosphereProfile(*arguments)


def test_invalid_column_requests_are_refused():
    profile = standard_profile()
    for request in ({"water_vapour_cm": -1.0}, {"ozone_du": np.inf}, {"water_vapour_cm": 1e6}):
        with pytest.raises(InvalidGasProfileError):
            profile.scaled(**request)
    dry = AtmosphereProfile([0.0, 2.0], [900.0, 800.0], [280.0, 280.0], {"H2O": [0.0, 0.0]})
    with pytest.raises(InvalidGasProfileError, match="zero"):
        dry.scaled(water_vapour_cm=1.0)
    with pytest.raises(InvalidGasProfileError, match="no O3"):
        dry.scaled(ozone_du=1.0)
    with pytest.raises(InvalidGasProfileError, match="surface_pressure"):
        standard_profile(surface_pressure_hpa=200.0)


@pytest.mark.parametrize("order", [2, 3])
def test_assembly_products_match_the_per_point_coupled_signal(make, order):
    """Against the exact per-point ADR-0001 terms, with s and t_d varying inside a cell."""
    table = make()
    t_dir = np.array([0.8, 0.9, 0.05])
    t_diffuse = np.array([0.1, 0.08, 0.004])
    s = np.array([0.3, 0.25, 0.02])
    sources = np.array([[1.0, 1.2, 0.1], [0.3, 0.2, 0.01]])
    moments = assembly_products(
        table,
        transmittance_up=t_dir,
        transmittance_up_diffuse=t_diffuse,
        irradiance=sources,
        spherical_albedo=s,
        order=order,
    )
    np.testing.assert_allclose(moments.direct, cell_mean(table, t_dir * sources), rtol=1e-12)
    np.testing.assert_allclose(moments.diffuse, cell_mean(table, t_diffuse * sources), rtol=1e-12)
    transfer = np.array([0.3, 0.9])
    for r in (0.0, 0.5, 1.0):
        increment = s * (transfer @ sources) / (1 - s * r)
        got = moments.coupling(transfer, r)
        # q^order with q = s |r - r0| / (1 - s r0) <= 0.3 * 0.5 / 0.85.
        bound = (0.3 * abs(r - 0.5) / 0.85) ** order + 1e-12
        for value, factor in zip(got, (t_dir, t_diffuse), strict=True):
            np.testing.assert_allclose(value, cell_mean(table, factor * increment), rtol=bound)
    # The product of cell means is a different number inside an absorbing cell.
    naive = cell_mean(table, t_dir) * cell_mean(table, s * (transfer @ sources))
    assert abs(naive[1] / cell_mean(table, t_dir * s * (transfer @ sources))[1] - 1) > 0.1


def test_assembly_products_refuse_bad_arguments(make):
    table = make()
    good = {
        "transmittance_up": np.ones(3),
        "transmittance_up_diffuse": np.zeros(3),
        "irradiance": np.ones((1, 3)),
        "spherical_albedo": np.zeros(3),
    }
    for bad in (
        {"irradiance": np.ones(3)},
        {"transmittance_up": np.ones(2)},
        {"spherical_albedo": np.ones(3)},
        {"order": 0},
        {"reference_reflectance": 2.0},
    ):
        with pytest.raises(InvalidGasArgumentError):
            assembly_products(table, **{**good, **bad})
