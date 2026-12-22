"""WP-2.0e: a spectrum that lacks a little of what a run needs is completed at use, or refused.

The oracle is the rule itself on spectra built from straight lines, where each filled value
follows by hand.
"""

from __future__ import annotations

import numpy as np
import pytest
from tests.materials.viewkit import Spec, make_pack

from orss.core import SpectralGrid
from orss.materials import BridgedRange, GapBridge, MaterialPack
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
    values: np.ndarray, class_name: str = "polymer.pvc", left_out: np.ndarray = NONE
) -> tuple[np.ndarray, tuple[BridgedRange, ...] | None]:
    row = values.copy()
    done = bridge_row(row, GRID, np.ones(W.size, dtype=bool), left_out, class_name, GapBridge())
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
    assert (bridge(cut(values, last_nm + 5.0, 2500.0))[1] is not None) == fills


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


def test_a_short_wave_end_holds() -> None:
    row, done = bridge(cut(GREY, 400.0, 440.0))
    assert done is not None
    assert np.allclose(row, 0.3, rtol=0, atol=1e-12)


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


@pytest.mark.parametrize("class_name", ["vegetation.leaf_grass", "surface.dry_grassland"])
def test_no_line_is_drawn_across_the_red_edge_of_vegetation(class_name: str) -> None:
    assert bridge(cut(LEAF, 690.0, 720.0), class_name)[1] is None
    assert bridge(cut(LEAF, 755.0, 770.0), class_name)[1] is not None
    assert bridge(cut(GREY, 690.0, 720.0))[1] is not None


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
