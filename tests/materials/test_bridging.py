"""WP-2.0e: a spectrum that lacks a little of what a run needs is completed at use, or refused.

The oracle is the rule itself on spectra built from straight lines, where each filled value
follows by hand.
"""

from __future__ import annotations

import numpy as np
import pytest
from tests.materials.viewkit import Spec, make_pack

from orss.core import SpectralGrid
from orss.materials import BridgedRange, GapBridge, MaterialPack, bridging
from orss.materials.bridging import bridge_row

GRID = SpectralGrid.regular(400.0, 2500.0, 5.0)
W = GRID.wavelength_nm
NONE = np.zeros(W.size, dtype=bool)
LEAF = np.where(W < 700.0, 0.05, 0.45)  # NDVI 0.8
GREY = np.full(W.size, 0.3)


def cut(values: np.ndarray, low: float, high: float) -> np.ndarray:
    """``values`` unmeasured from ``low`` to ``high`` nm, both included."""
    return np.where((low <= W) & (high >= W), np.nan, values)


def bridge(
    values: np.ndarray,
    class_name: str = "polymer.pvc",
    left_out: np.ndarray = NONE,
    why: list[str] | None = None,
) -> tuple[np.ndarray, tuple[BridgedRange, ...] | None]:
    row = values.copy()
    done = bridge_row(
        row, GRID, np.ones(W.size, dtype=bool), left_out, class_name, GapBridge(), why
    )
    return row, done


def test_a_gap_is_a_straight_line_between_its_neighbours() -> None:
    values = 0.1 + 1e-4 * (W - 400.0)
    row, done = bridge(cut(values, 1500.0, 1545.0))  # 10 points: 50 nm
    assert done is not None
    np.testing.assert_allclose(row, values, rtol=0, atol=1e-12)
    (part,) = done
    assert (part.low_nm, part.high_nm, part.method) == (1497.5, 1547.5, "linear")
    assert part.width_nm == pytest.approx(50.0, rel=1e-12, abs=0)


def test_a_gap_one_step_over_the_limit_is_refused() -> None:
    assert bridge(cut(GREY, 1500.0, 1550.0))[1] is None  # 11 points: 55 nm


def test_width_is_counted_outside_the_ranges_the_run_leaves_out() -> None:
    water = (W > 1340.0) & (W < 1460.0)
    _, done = bridge(cut(GREY, 1320.0, 1480.0), left_out=water)
    assert done is not None
    assert done[0].width_nm == pytest.approx(50.0, rel=1e-12, abs=0)  # 1320-1340 and 1460-1480
    assert (done[0].low_nm, done[0].high_nm) == (1317.5, 1482.5)  # the whole stretch is reported


@pytest.mark.parametrize(
    ("values", "last_nm", "fills"),
    [
        (GREY, 2425.0, True),  # 75 nm
        (GREY, 2420.0, False),
        (LEAF, 2400.0, True),  # 100 nm, green
        (LEAF, 2395.0, False),
    ],
)
def test_the_end_limit_is_100_nm_for_green_vegetation_and_75_otherwise(
    values: np.ndarray, last_nm: float, fills: bool
) -> None:
    name = "surface.lawn" if values is LEAF else "polymer.pvc"
    assert (bridge(cut(values, last_nm + 5.0, 2500.0), name)[1] is not None) == fills


@pytest.mark.parametrize("class_name", ["polymer.pvc", "soil.dry.loam", "npv.litter"])
def test_only_a_vegetation_or_surface_class_is_green_vegetation(class_name: str) -> None:
    assert bridge(cut(LEAF, 2405.0, 2500.0), class_name)[1] is None


def test_an_end_holds_a_rising_spectrum() -> None:
    values = 0.1 + 1e-4 * (W - 400.0)
    row, done = bridge(cut(values, 2455.0, 2500.0))
    assert done is not None
    assert done[0].method == "end_hold"
    # the mean of the last 10 nm (2440, 2445, 2450)
    assert np.allclose(row[W > 2450.0], values[W == 2445.0], rtol=0, atol=1e-12)


def test_an_end_follows_a_falling_slope_but_not_below_half_the_level() -> None:
    values = np.where(W < 2400.0, 0.3, 0.3 - 2e-3 * (W - 2400.0))
    row, done = bridge(cut(values, 2430.0, 2500.0))
    assert done is not None
    assert done[0].method == "end_trend"
    level = 0.3 - 2e-3 * 20.0  # at 2420 nm, the centre of the last 10 nm
    line = level - 2e-3 * (W[W >= 2430.0] - 2420.0)
    np.testing.assert_allclose(row[W >= 2430.0], np.maximum(line, 0.5 * level), rtol=0, atol=1e-12)
    assert row[-1] == pytest.approx(0.5 * level, rel=1e-12, abs=0)


def test_a_short_wave_end_of_up_to_25_nm_holds_and_a_longer_one_is_refused() -> None:
    values = 0.1 + 1e-4 * (W - 400.0)
    row, done = bridge(cut(values, 400.0, 420.0))  # 425 is measured: 25 nm
    assert done is not None
    assert done[0].method == "end_hold"
    # the mean of the first 10 nm (425, 430, 435)
    assert np.allclose(row[W <= 420.0], values[W == 430.0], rtol=0, atol=1e-12)
    why: list[str] = []
    assert bridge(cut(values, 400.0, 425.0), why=why)[1] is None
    assert "short-wave end is filled up to 25 nm" in why[0]


@pytest.mark.parametrize(("low", "high"), [(955.0, 990.0), (1185.0, 1215.0)])
def test_a_liquid_water_band_is_never_bridged(low: float, high: float) -> None:
    assert bridge(cut(GREY, low, high))[1] is None


def test_the_field_gap_beside_the_leaf_water_band_is_bridged() -> None:
    assert bridge(cut(LEAF, 925.0, 950.0))[1] is not None


@pytest.mark.parametrize(("low", "high"), [(2175.0, 2195.0), (2310.0, 2340.0)])
def test_clay_and_carbonate_bands_are_guarded_for_minerals_only(low: float, high: float) -> None:
    for name in ("soil.dry.loam", "rock.limestone", "sand.dry", "pavement.concrete"):
        assert bridge(cut(GREY, low, high), name)[1] is None, name
    assert bridge(cut(GREY, low, high), "polymer.pvc")[1] is not None


@pytest.mark.parametrize(("low", "high"), [(2115.0, 2135.0), (2260.0, 2280.0), (2375.0, 2390.0)])
def test_a_gap_in_a_mineral_is_guarded_more_widely_than_an_end(low: float, high: float) -> None:
    assert bridge(cut(GREY, low, high), "soil.dry.loam")[1] is None


def test_an_end_of_a_mineral_is_not_stopped_by_the_wider_gap_guard() -> None:
    assert bridge(cut(GREY, 2380.0, 2500.0), "metal.painted")[1] is None  # 125 nm: too long
    assert bridge(cut(GREY, 2430.0, 2500.0), "soil.dry.loam")[1] is not None
    assert bridge(cut(GREY, 2060.0, 2080.0), "soil.dry.loam")[1] is not None


def test_the_carbon_hydrogen_overtone_is_guarded_for_polymers() -> None:
    why: list[str] = []
    assert bridge(cut(GREY, 1720.0, 1745.0), "polymer.pvc", why=why)[1] is None
    assert "guarded polymer range 1710 to 1755 nm" in why[0]
    assert bridge(cut(GREY, 1720.0, 1745.0), "metal.painted")[1] is not None


@pytest.mark.parametrize("class_name", ["vegetation.leaf_grass", "surface.dry_grassland"])
def test_the_red_edge_of_vegetation_is_never_estimated(class_name: str) -> None:
    assert bridge(cut(LEAF, 690.0, 720.0), class_name)[1] is None
    assert bridge(cut(LEAF, 755.0, 770.0), class_name)[1] is not None
    assert bridge(cut(GREY, 690.0, 720.0))[1] is not None
    # an end too: needed up to 755 nm, measured up to 695 nm
    row = cut(LEAF, 700.0, 2500.0)
    why: list[str] = []
    assert bridge_row(row, GRID, W <= 755.0, NONE, class_name, GapBridge(), why) is None
    assert "red-edge" in why[0]


@pytest.mark.parametrize(
    ("values", "class_name", "expected"),
    [
        (cut(GREY, 1500.0, 1545.0), "polymer.pvc", "a gap is filled up to 50 nm"),
        (cut(GREY, 2400.0, 2500.0), "polymer.pvc", "a long-wave end is filled up to 75 nm"),
        (cut(GREY, 955.0, 990.0), "polymer.pvc", "liquid-water band at 970 nm"),
        (np.full(W.size, np.nan), "polymer.pvc", "no measured value"),
    ],
)
def test_a_refusal_says_what_is_missing_and_which_limit(
    values: np.ndarray, class_name: str, expected: str
) -> None:
    why: list[str] = []
    if "a gap" in expected:
        values = cut(GREY, 1500.0, 1550.0)
    assert bridge(values, class_name, why=why)[1] is None
    assert expected in why[0]


#: a table whose every entry differs, so that a wrong look-up is seen
TABLE = {
    "gap": {"man_made": {10: 0.01, 50: 0.02}, "concrete": {10: 0.03, 50: 0.04}},
    "end": {"man_made": {25: 0.05, 100: 0.06}},
    "start": {"man_made": {10: 0.07, 25: 0.08}},
    "vapour_needed": {"man_made": {1400: 0.09, 1900: 0.001}},
    "vapour_inside": {"man_made": {1400: 0.11, 1900: 0.12}},
}


@pytest.mark.parametrize(
    ("low", "high", "class_name", "error_p95"),
    [
        (1500.0, 1505.0, "polymer.pvc", 0.01),  # 10 nm: the narrowest row
        (1500.0, 1520.0, "polymer.pvc", 0.02),
        (2455.0, 2500.0, "polymer.pvc", 0.06),  # an end of 55 nm, not a gap
        (2485.0, 2500.0, "polymer.pvc", 0.05),
        (400.0, 405.0, "polymer.pvc", 0.07),
        (400.0, 415.0, "polymer.pvc", 0.08),
        (1500.0, 1505.0, "pavement.concrete", 0.03),
    ],
)
def test_the_quoted_error_is_that_of_the_kind_group_and_width(
    monkeypatch: pytest.MonkeyPatch, low: float, high: float, class_name: str, error_p95: float
) -> None:
    monkeypatch.setattr(bridging, "_errors", lambda: TABLE)
    _, done = bridge(cut(GREY, low, high), class_name)
    assert done is not None
    assert done[0].error_p95 == error_p95
    assert done[0].error_vapour_p95 is None


@pytest.mark.parametrize(
    ("low", "high", "needed", "inside"),
    [(1330.0, 1480.0, 0.09, 0.11), (1780.0, 1975.0, 0.02, 0.12)],
)
def test_a_gap_over_a_water_band_quotes_the_errors_measured_there(
    monkeypatch: pytest.MonkeyPatch, low: float, high: float, needed: float, inside: float
) -> None:
    monkeypatch.setattr(bridging, "_errors", lambda: TABLE)
    water = ((W > 1340.0) & (W < 1460.0)) | ((W > 1790.0) & (W < 1960.0))
    _, done = bridge(cut(GREY, low, high), left_out=water)
    assert done is not None
    # the larger of the width's row and the water row for the needed part
    assert done[0].error_p95 == needed
    assert done[0].error_vapour_p95 == inside


def test_the_level_is_the_estimate_at_the_far_edge() -> None:
    values = np.where(W < 2400.0, 0.3, 0.3 - 1e-3 * (W - 2400.0))
    row, done = bridge(cut(values, 2455.0, 2500.0))
    assert done is not None
    assert done[0].level == pytest.approx(row[-1], rel=1e-12, abs=0)
    assert done[0].level < 0.25


def test_the_shipped_table_has_every_kind_and_band() -> None:
    table = bridging._errors()
    assert {"gap", "end", "start", "vapour_needed", "vapour_inside"} <= set(table)
    for kind in ("vapour_needed", "vapour_inside"):
        for group, rows in table[kind].items():
            assert set(rows) <= {1400, 1900}, group


def pack_of(values: np.ndarray) -> MaterialPack:
    return make_pack(GRID, [Spec(values, class_name="polymer.pvc")])


def test_the_pack_keeps_nan_and_a_view_without_a_bridge_is_as_before() -> None:
    pack = pack_of(cut(GREY, 2455.0, 2500.0))
    run = SpectralGrid.regular(400.0, 2500.0, 5.0)
    assert len(pack.for_run(run, [(400.0, 2500.0)], fill="linear").records) == 0
    view = pack.for_run(run, [(400.0, 2500.0)], fill="linear", bridge=GapBridge())
    assert len(view.records) == 1
    assert np.isfinite(view.values).all()
    assert np.isnan(pack.values[0, W > 2450.0]).all()
    (part,) = view.bridged[0]
    assert (part.low_nm, part.high_nm) == (2452.5, 2500.0)
    assert view.measured_ranges_nm[0][-1][1] == pytest.approx(2452.5, rel=1e-12, abs=0)


def test_what_the_run_does_not_need_is_not_recorded_as_bridged() -> None:
    pack = pack_of(cut(GREY, 2455.0, 2500.0))
    view = pack.for_run(GRID, [(400.0, 900.0)], fill="linear", bridge=GapBridge())
    assert view.bridged == ((),)
