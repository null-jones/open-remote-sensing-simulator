"""WP-1.3i item 2: the default floor is 0.55 and the measured fraction is computed over the
intersection of the pack range with 400-2500 nm when the pack extends beyond it."""

from __future__ import annotations

import numpy as np
import pytest
from missingkit import axis, pipeline, rejected
from test_preparation_fixes import curve

from orss.core import SpectralGrid
from orss.materials.processing import coverage_span_nm
from orss.materials.report import ReasonCode
from orss.materials.selection import ProcessingOptions


@pytest.mark.parametrize(
    ("start", "stop", "span"),
    [
        (400.0, 2500.0, (400.0, 2500.0)),  # the reference range itself
        (350.0, 2500.0, (400.0, 2500.0)),  # extends below
        (400.0, 2600.0, (400.0, 2500.0)),  # extends above
        (300.0, 2700.0, (400.0, 2500.0)),  # both
        (500.0, 1000.0, (500.0, 1000.0)),  # inside: its own range
        (350.0, 450.0, (400.0, 450.0)),  # overlaps the edge
        (2400.0, 2800.0, (2400.0, 2500.0)),
        (8000.0, 12000.0, (8000.0, 12000.0)),  # thermal: no overlap, whole range
        (100.0, 400.0, (100.0, 400.0)),  # touches only at a point: whole range
    ],
)
def test_coverage_span_rule(start: float, stop: float, span: tuple[float, float]) -> None:
    """Item 2: the span rule, case by case."""
    assert coverage_span_nm(SpectralGrid.regular(start, stop, 50.0)) == span


def test_default_floor_is_0_55() -> None:
    """Item 2: the default."""
    assert ProcessingOptions().min_measured_fraction == 0.55


def ghisa_like(start: float, stop: float) -> tuple[np.ndarray, np.ndarray]:
    """A spectrum measured from 400 to 1250 and from 1500 to 2250 nm (GHISA-like: 0.605 of
    400-2500 nm: (850 + 750) / 2100 = 0.762 here; the numbers below are by construction)."""
    wl = axis(start, stop, 5.0)
    return wl, curve(wl)


def measured_between(wl: np.ndarray, ranges: list[tuple[float, float]]) -> np.ndarray:
    keep = np.zeros(wl.size, dtype=bool)
    for lo, hi in ranges:
        keep |= (wl >= lo) & (wl <= hi)
    values = curve(wl)
    values[~keep] = np.nan
    return values


def test_a_spectrum_measured_over_60_percent_survives_a_pack_extending_below_400() -> None:
    """Item 2: measured 400-1670 nm (1270 of 2100 = 0.605 of 400-2500 nm), nothing below 400. On
    the pack 400-2500 nm the fraction is 0.605; on the pack 350-2500 nm it is still 0.605 (the
    range is cut to 400-2500), where over the whole range it would be 0.591 (GHISA CONUS: 0.605
    and 0.591 with the old rule at floor 0.6: all its 6988 spectra dropped)."""
    wl = axis(380.0, 2520.0, 5.0)
    values = measured_between(wl, [(400.0, 1670.0)])
    for start in (400.0, 350.0, 300.0):
        grid = SpectralGrid.regular(start, 2500.0, 5.0)
        out = pipeline(wl, values, grid=grid, options=ProcessingOptions(min_measured_fraction=0.6))
        assert out.row is not None, (start, out.rejected)
        assert out.row.measured_fraction == pytest.approx(1270.0 / 2100.0, rel=0.01, abs=0)


def test_a_spectrum_measured_in_the_extension_only_does_not_count_for_it() -> None:
    """Item 2: a spectrum measured 350-1100 nm on the pack 350-2500 nm: its 400-1100 nm part is
    700 of 2100 nm: 0.333; refused (the 50 nm below 400 nm do not help it)."""
    wl = axis(350.0, 1100.0, 5.0)
    grid = SpectralGrid.regular(350.0, 2500.0, 5.0)
    refusal = rejected(wl, curve(wl), grid=grid)
    assert refusal.reason is ReasonCode.INSUFFICIENT_COVERAGE
    assert "400" in refusal.detail
    assert "2500" in refusal.detail


def test_floor_boundary_at_0_55_on_the_reference_pack() -> None:
    """Item 2: measured 400-1555 nm of 400-2500: 1155/2100 = 0.55 exactly (admitted); 400-1550
    nm: 0.5476 (refused)."""
    grid = SpectralGrid.regular(400.0, 2500.0, 5.0)
    wl = axis(380.0, 2520.0, 5.0)
    ok = pipeline(wl, measured_between(wl, [(400.0, 1555.0)]), grid=grid)
    assert ok.row is not None, ok.rejected
    short = pipeline(wl, measured_between(wl, [(400.0, 1545.0)]), grid=grid)
    assert short.rejected is not None
    assert short.rejected.reason is ReasonCode.INSUFFICIENT_COVERAGE


def test_a_pack_range_outside_400_2500_uses_its_whole_range() -> None:
    """Item 2: a 8000-12000 nm pack: the fraction is over 8000-12000 nm (a spectrum measuring
    half of it is refused; one measuring 70 % is kept)."""
    grid = SpectralGrid.regular(8000.0, 12000.0, 50.0)
    wl = axis(7900.0, 12100.0, 10.0)
    half = measured_between(wl, [(8000.0, 10000.0)])
    assert pipeline(wl, half, grid=grid).rejected is not None
    most = measured_between(wl, [(8000.0, 10800.0)])
    out = pipeline(wl, most, grid=grid)
    assert out.row is not None, out.rejected
    assert out.row.measured_fraction == pytest.approx(0.70, rel=0.02, abs=0)
