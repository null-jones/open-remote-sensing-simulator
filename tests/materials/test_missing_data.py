"""WP-1.3e: missing data, gap filling and flexible coverage in spectrum preparation.

Each test names the rule (R1 to R8) or the review defect (blockers A and B) it proves. Oracles
are independent of the code under test: straight lines and parabolas written out by hand,
hand-computed nanometre weights, the closed form of the expectation of a clipped Gaussian.
Seeds come from ``numpy.random.SeedSequence`` and are stated in each test.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from missingkit import GRID_5NM, axis, pipeline, prepared_ok, ranges_of, rejected, smooth
from numpy.typing import NDArray

from orss.core import SpectralGrid
from orss.errors import MaterialError
from orss.materials.processing import (
    Rejected,
    assess_pack_row,
    estimate_noise,
    find_axis_holes,
)
from orss.materials.report import ReasonCode
from orss.materials.selection import ProcessingOptions

#: Reflectance sample noise is not removed by the 1.5e-4 laboratory level; threshold margin.
THRESHOLD = ProcessingOptions().noise_threshold


def inside(ranges: list[tuple[float, float]], wavelength_nm: float) -> bool:
    return any(lo <= wavelength_nm <= hi for lo, hi in ranges)


def grid_values(outcome_values: NDArray[np.float64], low: float, high: float) -> NDArray:
    wl = GRID_5NM.wavelength_nm
    return outcome_values[(wl >= low) & (wl <= high)]


# ------------------------------------------------------------------------- R1 axis holes


class TestAxisHoles:
    """R1 ``axis_hole`` and blocker A: omitted wavelengths are missing, never bridged."""

    def test_find_axis_holes_needs_both_conditions(self) -> None:
        """R1: a step is a hole only if above the gap limit AND above 2.5x the local median."""
        base = axis(400.0, 1000.0, 15.0)
        # 15 nm steps with one 30 nm step (2x local: not a hole) and one 45 nm step (3x: hole).
        wl = np.concatenate([base[:10], base[11:20], base[22:]])
        steps = np.diff(wl)
        assert sorted({round(float(s)) for s in steps}) == [15, 30, 45]
        holes = find_axis_holes(wl, 10.0)
        assert [round(float(steps[k])) for k in holes] == [45]
        # A 15 nm axis alone (above the 10 nm limit, but equal to its local median): no hole.
        assert find_axis_holes(base, 10.0).size == 0
        # A 7 nm omission in a 1 nm axis is 7x the local step but under the 10 nm limit.
        fine = np.concatenate([axis(400.0, 500.0, 1.0), axis(507.0, 600.0, 1.0)])
        assert find_axis_holes(fine, 10.0).size == 0
        # A 12 nm omission is above both.
        fine = np.concatenate([axis(400.0, 500.0, 1.0), axis(512.0, 600.0, 1.0)])
        assert [round(float(np.diff(fine)[k])) for k in find_axis_holes(fine, 10.0)] == [12]

    def test_a_coarse_instrument_segment_is_not_a_hole(self) -> None:
        """R1: 1 nm steps then 10.1 nm steps (a SWIR segment): the join is not a hole."""
        wl = np.concatenate([axis(350.0, 1000.0, 1.0), axis(1010.0, 2500.0, 10.1)])
        assert find_axis_holes(wl, 10.0).size == 0

    def test_hole_of_150_nm_is_missing_not_bridged_by_interpolation(self) -> None:
        """Blocker A, R1, R3: 150 nm of samples deleted from a 5 nm axis (interpolation)."""
        wl = axis(380.0, 2520.0, 5.0)
        keep = (wl <= 1000.0) | (wl >= 1150.0)
        out = pipeline(wl[keep], smooth(wl[keep]))
        assert out.prepared is not None
        assert ranges_of(out.prepared, "axis_hole") == [(1000.0, 1150.0)]
        pack = out.values
        for g, value in zip(GRID_5NM.wavelength_nm, pack, strict=True):
            if 1005.0 <= g <= 1145.0:  # margin of one grid step from the hole's edge samples
                assert math.isnan(value), g  # the old code returned the straight line here
            elif g <= 995.0 or g >= 1155.0:
                assert value == pytest.approx(float(smooth(g)), rel=0, abs=1e-6), g
        # measured fraction: the hole removes (1150 - 1000) / 2100 of the range (+- one step).
        assert out.row is not None
        assert out.row.measured_fraction == pytest.approx(1.0 - 150.0 / 2100.0, rel=0, abs=5e-3)

    def test_hole_of_150_nm_is_missing_not_bridged_by_bin_averaging(self) -> None:
        """Blocker A, R1, R3: the same hole in a 1 nm axis, resampled by bin averaging."""
        wl = axis(380.0, 2520.0, 1.0)
        keep = (wl <= 1000.0) | (wl >= 1150.0)
        out = pipeline(wl[keep], smooth(wl[keep]))
        assert out.prepared is not None
        for g, value in zip(GRID_5NM.wavelength_nm, out.values, strict=True):
            if 1005.0 <= g <= 1145.0:
                assert math.isnan(value), g
            elif 405.0 <= g <= 995.0 or 1155.0 <= g <= 2495.0:  # not the half bins at the ends
                # bin mean of a smooth function: |f''| w^2/24 = 9e-6 (w = 5 nm) + float32 rounding
                assert value == pytest.approx(float(smooth(g)), rel=0, abs=2e-5), g

    def test_dlr_like_axis_with_two_holes(self) -> None:
        """Blocker A: a 15 nm axis lacking 1330-1390 and 1776-2086 nm (as in the DLR urban set)."""
        wl = axis(350.0, 2500.0, 15.0)
        keep = ~(((wl > 1329.0) & (wl < 1391.0)) | ((wl > 1776.0) & (wl < 2086.0)))
        out = pipeline(wl[keep], smooth(wl[keep]))
        holes = ranges_of(out.prepared, "axis_hole")  # type: ignore[arg-type]
        assert len(holes) == 2
        assert holes[0][0] == pytest.approx(1325.0, abs=15.0)
        assert 55.0 <= holes[0][1] - holes[0][0] <= 90.0
        assert 300.0 <= holes[1][1] - holes[1][0] <= 340.0
        # every finite pack value lies within one source step of a source sample
        finite = np.isfinite(out.values)
        nearest = np.abs(GRID_5NM.wavelength_nm[:, None] - wl[keep][None, :]).min(axis=1)
        assert nearest[finite].max() <= 15.0
        for g in (1350.0, 1800.0, 1900.0, 2000.0):
            assert math.isnan(out.values[int((g - 400.0) / 5.0)])
        assert np.isfinite(out.values[int((1500.0 - 400.0) / 5.0)])

    def test_two_sample_spectrum_is_excluded(self) -> None:
        """Blocker A: a 'spectrum' of two samples, at 350 and 2500 nm, is not admitted."""
        result = rejected(np.array([350.0, 2500.0]), np.array([0.3, 0.4]))
        assert result.reason is ReasonCode.TOO_FEW_SAMPLES
        assert "min_source_samples" in result.detail

    def test_few_samples_floor_is_on_valid_samples_in_the_pack_range(self) -> None:
        """R6: 9 valid samples in the range fail, 12 pass (floor 10; margin of 1 and 2)."""
        grid = SpectralGrid.regular(400.0, 1200.0, 100.0)
        for count, ok in ((9, False), (12, True)):
            wl = np.linspace(380.0, 1220.0, count + 2)  # two samples outside the range
            wl[1], wl[-2] = 400.0, 1200.0  # the first and last inside samples on the grid ends
            wl = np.sort(wl)
            values = smooth(wl)
            out = pipeline(wl, values, grid=grid)
            assert (out.rejected is None) is ok, (count, out.rejected)
            if not ok:
                assert out.rejected is not None
                assert out.rejected.reason is ReasonCode.TOO_FEW_SAMPLES

    def test_constant_spectrum_is_excluded(self) -> None:
        """R6: finite values in the pack range all identical: its own reason, also for zeros."""
        wl = axis(380.0, 2520.0, 5.0)
        for level in (0.5, 0.0):
            result = rejected(wl, np.full(wl.size, level))
            assert result.reason is ReasonCode.CONSTANT_VALUES
            assert "equal" in result.detail
        # two distinct values anywhere are enough
        values = np.full(wl.size, 0.5)
        values[::2] = 0.5001  # (alternating: a perfectly straight run would be a provider bridge)
        assert pipeline(wl, values).rejected is None


# ----------------------------------------------------------------------- R1 other marks


class TestMarks:
    """R1: not_finite, out_of_range, zero_run and noisy samples are missing, with ranges."""

    def test_not_finite_samples_are_marked_with_their_range(self) -> None:
        """R1 ``not_finite``: NaN and infinity become missing, recorded first to last."""
        wl = axis(380.0, 2520.0, 1.0)
        values = smooth(wl)
        values[(wl >= 700.0) & (wl <= 703.0)] = np.nan
        values[(wl >= 1500.0) & (wl <= 1520.0)] = np.nan
        values[(wl >= 2000.0) & (wl <= 2001.0)] = np.inf
        prepared = prepared_ok(wl, values)
        assert ranges_of(prepared, "not_finite") == [
            (700.0, 703.0),
            (1500.0, 1520.0),
            (2000.0, 2001.0),
        ]
        assert prepared.marked_samples["not_finite"] == 4 + 21 + 2

    def test_out_of_range_samples_become_missing_not_an_exclusion(self) -> None:
        """R1 ``out_of_range``: isolated samples beyond the tolerance are marked, spectrum kept."""
        wl = axis(380.0, 2520.0, 1.0)
        values = smooth(wl)
        values[wl == 900.0] = 1.3
        values[wl == 1200.0] = -0.1
        values[wl == 1600.0] = -1.23e34
        outcome = pipeline(wl, values)
        assert outcome.rejected is None
        assert ranges_of(outcome.prepared, "out_of_range") == [  # type: ignore[arg-type]
            (900.0, 900.0),
            (1200.0, 1200.0),
            (1600.0, 1600.0),
        ]
        # neighbours are valid and the gaps narrow: filled by the straight line (R2)
        assert np.isfinite(outcome.values).all()

    @pytest.mark.parametrize(("count", "kept"), [(12, True), (32, False)])
    def test_out_of_range_fraction_rule_on_both_sides_of_the_threshold(
        self, count: int, kept: bool
    ) -> None:
        """R1: 3% of the in-range samples out of range keeps the spectrum, 8% excludes it."""
        # 401 samples in the pack range 400 to 800 nm; threshold 5% = 20 samples: margins 8, 12.
        grid = SpectralGrid.regular(400.0, 800.0, 10.0)
        wl = axis(390.0, 810.0, 1.0)
        values = smooth(wl)
        bad = np.arange(count) * 12 + 20  # isolated samples, 12 nm apart
        values[bad] = 1.5
        out = pipeline(wl, values, grid=grid)
        assert (out.rejected is None) is kept
        if not kept:
            assert out.rejected is not None
            assert out.rejected.reason is ReasonCode.OUT_OF_RANGE
            assert "max_out_of_range_fraction=0.05" in out.rejected.detail
            assert f"{count} of 401" in out.rejected.detail

    def test_all_sentinel_and_percent_spectra_are_still_excluded(self) -> None:
        """R1: a sentinel-only spectrum is excluded (not marked); percent data is scale_suspect."""
        wl = axis(380.0, 2520.0, 5.0)
        assert rejected(wl, np.full(wl.size, -1.23e34)).reason is ReasonCode.OUT_OF_RANGE
        assert rejected(wl, 100.0 * smooth(wl)).reason is ReasonCode.SCALE_SUSPECT
        dark_percent = np.full(wl.size, 1.0)
        dark_percent[::7] = 6.0
        assert rejected(wl, dark_percent).reason is ReasonCode.OUT_OF_RANGE

    def test_three_zeros_are_a_zero_run_and_two_are_not_in_a_dark_spectrum(self) -> None:
        """Blocker B, R1 ``zero_run``: three consecutive exact zeros are marked; two are kept
        when the spectrum is dark (median 0.05, below ``zero_pair_min_median``; WP-1.3i item
        4c)."""
        wl = axis(380.0, 2520.0, 1.0)
        values = 0.05 + 0.02 * smooth(wl)
        values[(wl >= 1000.0) & (wl <= 1002.0)] = 0.0  # three
        values[(wl >= 1500.0) & (wl <= 1501.0)] = 0.0  # two
        prepared = prepared_ok(wl, values)
        assert ranges_of(prepared, "zero_run") == [(1000.0, 1002.0)]
        assert prepared.marked_samples["zero_run"] == 3
        # the two zeros are kept as measured values: they reach the pack (here as part of a bin)
        assert ranges_of(prepared, "noisy") == []

    def test_a_pair_of_zeros_is_a_fill_value_in_a_bright_spectrum(self) -> None:
        """WP-1.3i item 4c: two consecutive exact zeros in a spectrum whose other values are far
        from zero (median 0.3, above 0.1) are a fill value: pairs every 50 nm are all marked;
        a single zero is kept; the option 0 turns the pair rule off."""
        wl = axis(380.0, 2520.0, 1.0)
        values = smooth(wl)
        pairs = np.arange(400.0, 2500.0, 50.0)
        for w in pairs:
            values[(wl >= w) & (wl <= w + 1.0)] = 0.0
        values[wl == 1234.0] = 0.0  # one zero
        prepared = prepared_ok(wl, values)
        marked = ranges_of(prepared, "zero_run")
        assert marked == [(float(w), float(w) + 1.0) for w in pairs]
        assert prepared.marked_samples["zero_run"] == 2 * pairs.size
        off = prepared_ok(wl, values, options=ProcessingOptions(zero_pair_min_median=0.0))
        assert ranges_of(off, "zero_run") == []

    def test_the_pair_rule_uses_the_median_of_the_non_zero_values(self) -> None:
        """WP-1.3i item 4c, boundary: the median of the spectrum's non-zero values is compared
        with 0.1: a spectrum at 0.12 has its zero pairs marked, one at 0.08 does not."""
        wl = axis(380.0, 2520.0, 1.0)
        for level, marked in ((0.12, True), (0.08, False)):
            values = level + 0.002 * smooth(wl)
            values[(wl >= 1000.0) & (wl <= 1001.0)] = 0.0
            prepared = prepared_ok(wl, values)
            assert bool(ranges_of(prepared, "zero_run")) is marked, level

    def test_long_zero_fill_is_missing_in_the_pack(self) -> None:
        """Blocker B: a 120 nm run of exact zeros is NaN in the pack, not reflectance 0."""
        wl = axis(380.0, 2520.0, 1.0)
        values = smooth(wl)
        values[(wl >= 1800.0) & (wl <= 1920.0)] = 0.0
        out = pipeline(wl, values)
        for g in (1810.0, 1850.0, 1900.0):
            assert math.isnan(out.values[int((g - 400.0) / 5.0)])
        assert out.values[int((1700.0 - 400.0) / 5.0)] == pytest.approx(
            float(smooth(1700.0)), rel=0, abs=2e-5
        )


class TestNoise:
    """R1 ``noisy`` and blocker B: noise far above a surface feature's curvature is marked."""

    @staticmethod
    def field_like(step_nm: float, noise_sd: float, seed: int) -> tuple[NDArray, NDArray]:
        wl = axis(350.0, 2500.0, step_nm)
        values = smooth(wl)
        rng = np.random.default_rng(np.random.SeedSequence(20261220, spawn_key=(seed,)))
        band = (wl >= 1800.0) & (wl <= 1950.0)
        values[band] += rng.normal(0.0, noise_sd, int(band.sum()))
        return wl, values

    def test_water_vapour_noise_is_marked_there_and_nowhere_else(self) -> None:
        """Blocker B, R1: sd 0.02 noise in 1800-1950 nm is noisy there only (seed 20261220/0)."""
        wl, values = self.field_like(1.0, 0.02, 0)
        prepared = prepared_ok(wl, values)
        noisy = ranges_of(prepared, "noisy")
        assert noisy, "noise of 0.02 must be found"
        # every flagged range inside the band widened by one 25 nm segment ...
        assert all(lo >= 1775.0 and hi <= 1975.0 for lo, hi in noisy), noisy
        # ... and the band, less one segment at each end, is entirely flagged
        for g in np.arange(1830.0, 1921.0, 1.0):
            assert inside(noisy, float(g)), g
        assert {why for *_, why in prepared.missing_ranges_nm} == {"noisy"}
        # largest of ~6 windows, each with a relative sd of about 0.2: within a factor 2 of sigma
        assert prepared.noise_sigma_max is not None
        assert 0.01 < prepared.noise_sigma_max < 0.04
        # and the pack carries NaN in the band, the smooth value outside it
        out = pipeline(wl, values)
        assert math.isnan(out.values[int((1880.0 - 400.0) / 5.0)])
        assert out.values[int((1700.0 - 400.0) / 5.0)] == pytest.approx(
            float(smooth(1700.0)), rel=0, abs=2e-5
        )

    def test_steep_red_edge_is_not_noise(self) -> None:
        """R1: a red edge of slope 0.01 per nm (linear ramp and logistic) is flagged nowhere."""
        wl = axis(350.0, 2500.0, 1.0)
        for name, edge in (
            ("ramp", np.clip((wl - 700.0) * 0.01, 0.0, 0.5)),
            ("logistic", 0.45 / (1.0 + np.exp(-(wl - 720.0) / 10.0))),  # max slope 0.01125
        ):
            prepared = prepared_ok(wl, smooth(wl) + edge)
            assert prepared.missing_ranges_nm == (), name
            assert prepared.noise_sigma_max is not None
            assert prepared.noise_sigma_max < 0.5 * THRESHOLD, name  # a factor 2 of margin

    @pytest.mark.parametrize("step_nm", [1.0, 2.0])
    def test_narrow_doublet_is_not_noise(self, step_nm: float) -> None:
        """R1: two Gaussians 10 nm wide (FWHM), 0.1 deep, 20 nm apart: flagged nowhere."""
        wl = axis(350.0, 2500.0, step_nm)
        sigma = 10.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))
        values = smooth(wl)
        for centre in (2165.0, 2185.0):
            values = values - 0.1 * np.exp(-((wl - centre) ** 2) / (2.0 * sigma**2))
        prepared = prepared_ok(wl, values)
        assert prepared.missing_ranges_nm == ()
        assert prepared.noise_sigma_max is not None
        assert prepared.noise_sigma_max < 0.5 * THRESHOLD  # 4e-4 measured; factor 2 margin

    def test_fine_noise_estimate_needs_fine_steps_and_the_coarse_screen_takes_over(self) -> None:
        """R1 and WP-1.3i item 1c: with 5 nm steps the fine (cubic) estimate does not exist; the
        coarse screen finds the sd 0.02 noise of 1800-1950 nm there (and not with the screen
        off), and supplies the noise estimate."""
        wl, values = self.field_like(5.0, 0.02, 1)
        _, sigma = estimate_noise(wl, values, 2.0)
        assert np.isnan(sigma).all()
        off = prepared_ok(wl, values, options=ProcessingOptions(coarse_noise_lag_nm=0.0))
        assert ranges_of(off, "noisy") == []
        assert off.noise_sigma_median is None
        assert off.noise_sigma_max is None
        on = prepared_ok(wl, values)
        noisy = ranges_of(on, "noisy")
        assert noisy
        assert all(lo >= 1700.0 and hi <= 2050.0 for lo, hi in noisy), noisy
        assert on.noise_sigma_max is not None
        assert 0.01 < on.noise_sigma_max < 0.04

    def test_noise_estimate_recovers_white_noise_sd(self) -> None:
        """R1: the estimator returns sigma for white noise: 20 independent renders of 0.004."""
        wl = axis(400.0, 2500.0, 1.0)
        estimates = []
        for child in np.random.SeedSequence(20261221).spawn(20):
            rng = np.random.default_rng(child)
            _, sigma = estimate_noise(wl, 0.3 + rng.normal(0.0, 0.004, wl.size), 2.0)
            estimates.append(float(np.nanmean(sigma)))
        # one window of ~25 independent residuals has a relative sd of about 0.25; 84 windows
        # per render and 20 renders give 0.6 % of statistical error: 5 % is a wide margin.
        assert np.mean(estimates) == pytest.approx(0.004, rel=0.05, abs=0)

    def test_estimate_noise_ignores_samples_in_coarse_steps(self) -> None:
        """R1: steps above max_step_nm give NaN estimates (too coarse), steps below give numbers."""
        wl = axis(400.0, 800.0, 3.0)
        _, sigma = estimate_noise(wl, smooth(wl), 2.0)
        assert np.isnan(sigma).all()
        _, sigma = estimate_noise(wl, smooth(wl), 3.0)
        assert np.isfinite(sigma[2:-2]).all()

    def test_noise_threshold_is_an_option(self) -> None:
        """R1: raising noise_threshold above the noise leaves the band unmarked."""
        wl, values = self.field_like(1.0, 0.02, 2)
        relaxed = ProcessingOptions(noise_threshold=0.1)  # (the coarse screen scales with it)
        assert ranges_of(prepared_ok(wl, values, options=relaxed), "noisy") == []
        assert ranges_of(prepared_ok(wl, values), "noisy") != []


# ------------------------------------------------------------------------------ R2 filling


class TestFilling:
    """R2: linear fill of narrow runs, the curvature guard, no extrapolation."""

    def test_fill_equals_the_straight_line_between_the_bracketing_samples(self) -> None:
        """R2: three missing 1 nm samples are filled with the hand-written straight line."""
        wl = axis(380.0, 820.0, 1.0)
        values = smooth(wl)
        stored = values.astype(np.float32).astype(np.float64)
        i0 = int(np.flatnonzero(wl == 600.0)[0])
        values[i0 : i0 + 3] = np.nan  # 600, 601, 602; bracket 599 to 603 nm
        grid = SpectralGrid.regular(400.0, 800.0, 10.0)
        prepared = prepared_ok(wl, values, grid=grid)
        assert prepared.filled_ranges_nm == ((599.0, 603.0),)
        by_wl = dict(
            zip(prepared.grid.wavelength_nm.tolist(), prepared.values.tolist(), strict=True)
        )
        left, right = stored[i0 - 1], stored[i0 + 3]
        for k in range(3):
            line = left + (right - left) * (k + 1) / 4.0
            assert by_wl[600.0 + k] == pytest.approx(line, rel=1e-12, abs=0)

    def test_gap_limit_default_is_10_nm(self) -> None:
        """R2: the default limit is 10 nm: a bracket of 8 nm is filled, one of 12 nm is not."""
        assert ProcessingOptions().max_gap_nm == 10.0
        wl = axis(380.0, 820.0, 1.0)
        grid = SpectralGrid.regular(400.0, 800.0, 10.0)
        for missing, filled in ((7, True), (11, False)):  # bracket = missing + 1 nm
            values = smooth(wl)
            i0 = int(np.flatnonzero(wl == 600.0)[0])
            values[i0 : i0 + missing] = np.nan
            prepared = prepared_ok(wl, values, grid=grid)
            assert bool(prepared.filled_ranges_nm) is filled, missing
            assert bool(np.isnan(prepared.values).any()) is (not filled), missing
        # the old limit of 20 nm would have filled the 12 nm bracket
        values = smooth(wl)
        values[i0 : i0 + 11] = np.nan
        wide = ProcessingOptions(max_gap_nm=20.0)
        assert prepared_ok(wl, values, grid=grid, options=wide).filled_ranges_nm

    @staticmethod
    def parabola_case(a: float) -> tuple[NDArray, NDArray]:
        wl = axis(570.0, 630.0, 1.0)
        values = 0.3 + a * (wl - 600.0) ** 2
        values[(wl >= 597.0) & (wl <= 603.0)] = np.nan  # bracket 596 to 604 nm: W = 8
        return wl, values

    @pytest.mark.parametrize(("error", "filled"), [(0.001, True), (0.0035, False)])
    def test_curvature_guard_on_a_parabola(self, error: float, filled: bool) -> None:
        """R2: a parabola whose straight-line error is 0.001 is filled, one with 0.0035 is not."""
        width = 8.0
        a = 4.0 * error / width**2  # analytic: line across y = a x^2 errs by a W^2 / 4
        x = np.linspace(-width / 2.0, width / 2.0, 801)
        chord = a * (width / 2.0) ** 2  # the line through (+-W/2, a W^2 / 4)
        assert np.max(np.abs(chord - a * x**2)) == pytest.approx(error, rel=1e-12, abs=0)
        limit = ProcessingOptions().max_fill_error
        assert limit == 0.0025
        assert (error <= limit) is filled  # margins: 2.5x below, 1.4x above the limit
        wl, values = self.parabola_case(a)
        grid = SpectralGrid.regular(580.0, 620.0, 10.0)
        prepared = prepared_ok(wl, values, grid=grid)
        assert bool(prepared.filled_ranges_nm) is filled
        assert prepared.fills_refused == (0 if filled else 1)
        assert bool(np.isnan(prepared.values).any()) is (not filled)

    def test_fill_needs_two_flank_samples(self) -> None:
        """R2: a flank with fewer than two valid samples gives no fill (4 nm axis)."""
        wl = axis(380.0, 820.0, 4.0)
        values = smooth(wl)
        i = int(np.flatnonzero(wl == 600.0)[0])
        values[i] = np.nan
        values[i - 2] = np.nan  # the sample between them has no valid neighbour on either side
        grid = SpectralGrid.regular(400.0, 800.0, 10.0)
        prepared = prepared_ok(wl, values, grid=grid)
        assert prepared.filled_ranges_nm == ()
        assert prepared.fills_refused == 2
        assert np.isnan(prepared.values).sum() == 2
        # the same single missing sample with intact flanks is filled
        values = smooth(wl)
        values[i] = np.nan
        assert prepared_ok(wl, values, grid=grid).filled_ranges_nm == ((596.0, 604.0),)

    def test_leading_and_trailing_missing_runs_are_not_extrapolated(self) -> None:
        """R2, R3: missing at both ends of the grid: NaN at the grid ends, no exception."""
        grid = SpectralGrid.regular(400.0, 800.0, 10.0)
        wl = axis(395.0, 805.0, 1.0)
        values = smooth(wl)
        values[wl <= 412.0] = np.nan
        values[wl >= 790.0] = np.nan
        out = pipeline(wl, values, grid=grid)
        assert out.prepared is not None
        assert out.prepared.filled_ranges_nm == ()
        g = grid.wavelength_nm
        got = out.values
        assert np.isnan(got[g <= 410.0]).all()
        assert np.isnan(got[g >= 790.0]).all()
        interior = (g >= 420.0) & (g <= 780.0)
        assert np.isfinite(got[interior]).all()
        # bin mean over w = 10 nm: |f''| w^2 / 24 = 3.6e-5 plus float32 rounding
        assert got[interior] == pytest.approx(smooth(g[interior]), rel=0, abs=1e-4)

    def test_first_valid_sample_after_the_grid_start_is_nan_before_it(self) -> None:
        """R3: no valid sample at or below the grid start (the old code assumed one)."""
        grid = SpectralGrid.regular(400.0, 800.0, 10.0)
        wl = axis(380.0, 820.0, 5.0)
        values = smooth(wl)
        values[wl < 450.0] = np.nan
        out = pipeline(wl, values, grid=grid)
        assert out.prepared is not None
        g = grid.wavelength_nm
        assert np.isnan(out.values[g <= 440.0]).all()
        assert np.isfinite(out.values[g >= 460.0]).all()

    def test_last_valid_sample_before_the_grid_end_is_nan_after_it(self) -> None:
        """R3: no valid sample at or above the grid end (the old code assumed one)."""
        grid = SpectralGrid.regular(400.0, 800.0, 10.0)
        wl = axis(380.0, 820.0, 5.0)
        values = smooth(wl)
        values[wl > 700.0] = np.nan
        out = pipeline(wl, values, grid=grid)
        g = grid.wavelength_nm
        assert np.isnan(out.values[g >= 710.0]).all()
        assert np.isfinite(out.values[g <= 690.0]).all()

    def test_source_starting_after_the_grid_start_is_kept_if_coverage_allows(self) -> None:
        """R3, R5: a source covering 500-800 of a 400-800 grid is 76% measured and is kept."""
        grid = SpectralGrid.regular(400.0, 800.0, 10.0)
        wl = axis(500.0, 820.0, 5.0)
        out = pipeline(wl, smooth(wl), grid=grid)
        assert out.row is not None
        g = grid.wavelength_nm
        assert np.isnan(out.values[g < 500.0]).all()
        # finite bins: 500 to 790 nm (30 of width 10) and the half bin at 800: 305 of 400 nm
        assert out.row.measured_fraction == pytest.approx(305.0 / 400.0, rel=1e-12, abs=0)

    def test_source_without_overlap_is_refused_not_raised(self) -> None:
        """R3: a source entirely below (or above) the grid is coverage, not an exception."""
        grid = SpectralGrid.regular(400.0, 800.0, 10.0)
        wl = axis(100.0, 390.0, 5.0)
        assert rejected(wl, smooth(wl), grid=grid).reason is ReasonCode.INSUFFICIENT_COVERAGE
        wl = axis(810.0, 1000.0, 5.0)
        assert rejected(wl, smooth(wl), grid=grid).reason is ReasonCode.INSUFFICIENT_COVERAGE


# --------------------------------------------------------- R4 clipping, R5 coverage floor


class TestPackRow:
    """R4 and R5 on resampled values."""

    #: A non-uniform grid, 400 to 600 nm. Bin edges: 400, 405, 420, 445, 480, 550, 600, so
    #: the bin widths are 5, 15, 25, 35, 70, 50 nm (hand-computed from the midpoints).
    GRID = SpectralGrid(np.array([400.0, 410.0, 430.0, 460.0, 500.0, 600.0]))

    def row(self) -> NDArray[np.float64]:
        values = np.full(6, 0.4)
        values[2] = np.nan  # the 430 nm bin, 25 nm wide
        values[4] = np.nan  # the 500 nm bin, 70 nm wide
        return values

    def test_measured_fraction_is_weighted_by_nanometres(self) -> None:
        """R5: 4 of 6 values are finite (count 0.667) but 105 of 200 nm are (0.525)."""
        options = ProcessingOptions(min_measured_fraction=0.5)
        row = assess_pack_row(self.row(), self.GRID, options)
        assert not isinstance(row, Rejected)
        assert row.measured_fraction == pytest.approx(105.0 / 200.0, rel=1e-12, abs=0)
        assert row.measured_ranges_nm == ((400.0, 420.0), (445.0, 480.0), (550.0, 600.0))

    def test_floor_excludes_below_and_keeps_above(self) -> None:
        """R5: floor 0.55 excludes a spectrum measuring 0.525; floor 0.5 keeps it."""
        low = ProcessingOptions(min_measured_fraction=0.55)
        result = assess_pack_row(self.row(), self.GRID, low)
        assert isinstance(result, Rejected)
        assert result.reason is ReasonCode.INSUFFICIENT_COVERAGE
        assert "0.525" in result.detail
        assert "min_measured_fraction=0.55" in result.detail
        assert not isinstance(
            assess_pack_row(self.row(), self.GRID, ProcessingOptions(min_measured_fraction=0.5)),
            Rejected,
        )

    @pytest.mark.parametrize(("floor", "kept"), [(0.53, False), (0.52, True)])
    def test_floor_is_applied_within_half_a_percent(self, floor: float, kept: bool) -> None:
        """R5: the measured fraction is exactly 105/200 = 0.525 (hand count above, no rounding
        involved); floors 0.005 above and below it decide as written, so a floor shifted or
        loosened by 0.01 is detected."""
        result = assess_pack_row(
            self.row(), self.GRID, ProcessingOptions(min_measured_fraction=floor)
        )
        assert (not isinstance(result, Rejected)) is kept

    def test_default_floor_is_0_55(self) -> None:
        """WP-1.3i item 2: the default floor is 0.55 (GHISA CONUS measures 0.605 of 400 to
        2500 nm, 0.603 at 1 nm); a spectrum measuring 0.525 still fails by default."""
        assert ProcessingOptions().min_measured_fraction == 0.55
        assert isinstance(assess_pack_row(self.row(), self.GRID, ProcessingOptions()), Rejected)

    def test_required_ranges_must_be_fully_measured(self) -> None:
        """R5: a required range inside a measured range passes; one touching a gap, or spanning two
        measured ranges, fails."""
        base = {"min_measured_fraction": 0.5}
        inside_range = ProcessingOptions(required_ranges_nm=((450.0, 470.0),), **base)
        assert not isinstance(assess_pack_row(self.row(), self.GRID, inside_range), Rejected)
        in_gap = ProcessingOptions(required_ranges_nm=((425.0, 440.0),), **base)
        result = assess_pack_row(self.row(), self.GRID, in_gap)
        assert isinstance(result, Rejected)
        assert result.reason is ReasonCode.INSUFFICIENT_COVERAGE
        assert "425" in result.detail
        assert "440" in result.detail
        spanning = ProcessingOptions(required_ranges_nm=((410.0, 460.0),), **base)
        assert isinstance(assess_pack_row(self.row(), self.GRID, spanning), Rejected)

    def test_required_range_through_the_whole_pipeline(self) -> None:
        """R5: requiring 1800-1950 nm excludes a spectrum whose water band is missing."""
        wl = axis(380.0, 2520.0, 1.0)
        values = smooth(wl)
        values[(wl >= 1700.0) & (wl <= 2000.0)] = np.nan
        required = ProcessingOptions(required_ranges_nm=((1800.0, 1950.0),))
        assert pipeline(wl, values).rejected is None  # measured 86%: above the floor
        result = rejected(wl, values, options=required)
        assert result.reason is ReasonCode.INSUFFICIENT_COVERAGE
        assert "1800" in result.detail

    def test_clipping_is_recorded_with_ranges_and_signs(self) -> None:
        """R4: small excursions are clipped on the pack values; count, size, ranges, signs."""
        grid = SpectralGrid.regular(400.0, 490.0, 10.0)
        values = np.full(10, 0.5)
        values[2:4] = [-0.01, -0.004]  # 420, 430 nm
        values[6] = 1.012  # 460 nm
        values[8] = np.nan
        row = assess_pack_row(values, grid, ProcessingOptions(min_measured_fraction=0.5))
        assert not isinstance(row, Rejected)
        assert row.clipped_samples == 3
        assert row.clip_max_excursion == pytest.approx(0.012, rel=0, abs=1e-12)
        assert row.clip_ranges_nm == ((420.0, 430.0, -1), (460.0, 460.0, 1))
        assert row.values[2] == 0.0
        assert row.values[3] == 0.0
        assert row.values[6] == 1.0
        assert math.isnan(row.values[8])
        assert row.values[0] == 0.5

    def test_a_value_beyond_the_tolerance_is_an_internal_error(self) -> None:
        """R4: resampling cannot produce a value outside the tolerance from marked samples."""
        grid = SpectralGrid.regular(400.0, 440.0, 10.0)
        with pytest.raises(MaterialError, match="internal error"):
            assess_pack_row(np.array([0.5, 0.5, 1.2, 0.5, 0.5]), grid, ProcessingOptions())

    def test_averaging_precedes_clipping(self) -> None:
        """R4: dark noisy samples are averaged before clipping (60 renders; seed 20261222).

        True reflectance 0.002 with noise sd 0.004 per 1 nm sample, 5 samples per 5 nm pack
        value (the noise screen is off: noise_threshold=1). The expectation of the clipped
        mean of 5 is mu Phi(mu/s) + s phi(mu/s) with s = 0.004 / sqrt(5) = 1.79e-3, i.e. 2.12e-3;
        clipping the samples first would give mu Phi(mu/sd) + sd phi(mu/sd) = 2.79e-3 per value.
        """
        mu, sd, n = 0.002, 0.004, 5

        def clipped_mean(m: float, s: float) -> float:
            z = m / s
            cdf = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
            pdf = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
            return m * cdf + s * pdf

        expected = clipped_mean(mu, sd / math.sqrt(n))
        wrong = clipped_mean(mu, sd)
        assert wrong - expected > 4e-4  # the two answers are far apart
        grid = SpectralGrid.regular(500.0, 1500.0, 5.0)
        wl = axis(497.0, 1503.0, 1.0)
        options = ProcessingOptions(noise_threshold=1.0)
        render_means = []
        clipped_total = 0
        for child in np.random.SeedSequence(20261222).spawn(60):
            rng = np.random.default_rng(child)
            out = pipeline(wl, mu + rng.normal(0.0, sd, wl.size), grid=grid, options=options)
            assert out.row is not None
            render_means.append(float(np.mean(out.values[1:-1])))  # full bins: drop the half bins
            clipped_total += out.row.clipped_samples
        means = np.array(render_means)
        standard_error = float(means.std(ddof=1) / math.sqrt(means.size))
        z_expected = (float(means.mean()) - expected) / standard_error
        z_wrong = (float(means.mean()) - wrong) / standard_error
        assert abs(z_expected) < 5.0
        assert abs(z_wrong) > 10.0
        assert abs(float(means.mean()) - expected) < 1e-4  # a sixth of the 6.7e-4 separation
        assert clipped_total > 1000  # about 20 % of the 199 values per render: not trivial


# ------------------------------------------------------------------------------ R7 the record


class TestRecord:
    """R7: what a prepared spectrum records."""

    def test_record_fields_for_a_spectrum_with_every_kind_of_mark(self) -> None:
        """R7: missing ranges with reasons, filled range, step and sample counts."""
        wl = axis(350.0, 2500.0, 1.0)
        keep = (wl <= 1000.0) | (wl >= 1150.0)  # axis hole 1000-1150
        wl = wl[keep]
        values = smooth(wl)
        values[(wl >= 600.0) & (wl <= 602.0)] = np.nan  # not_finite, filled
        values[wl == 700.0] = 2.0  # out_of_range, filled (not also a spike)
        values[(wl >= 800.0) & (wl <= 803.0)] = 0.0  # zero_run, filled
        prepared = prepared_ok(wl, values)
        assert prepared.missing_ranges_nm == (
            (600.0, 602.0, "not_finite"),
            (700.0, 700.0, "out_of_range"),
            (800.0, 803.0, "zero_run"),
            (1000.0, 1150.0, "axis_hole"),
        )
        assert prepared.filled_ranges_nm == ((599.0, 603.0), (699.0, 701.0), (799.0, 804.0))
        assert prepared.source_max_step_nm == 1.0  # the hole is not counted as a step
        assert prepared.fills_refused == 0
        assert prepared.source_valid_samples == int(
            np.sum((wl >= 400.0) & (wl <= 2500.0)) - 3 - 1 - 4
        )
        assert prepared.source_min_nm == 350.0
        assert prepared.source_max_nm == 2500.0

    def test_missing_ranges_are_clipped_to_the_pack_range(self) -> None:
        """R7: a mark below the grid start is recorded only inside the pack range."""
        grid = SpectralGrid.regular(400.0, 800.0, 10.0)
        wl = axis(380.0, 820.0, 1.0)
        values = smooth(wl)
        values[(wl >= 390.0) & (wl <= 405.0)] = np.nan
        values[wl == 385.0] = 3.0
        prepared = prepared_ok(wl, values, grid=grid)
        assert prepared.missing_ranges_nm == ((400.0, 405.0, "not_finite"),)

    def test_pack_row_fields_for_a_partly_measured_spectrum(self) -> None:
        """R7: measured ranges and fraction of a spectrum with a 100 nm hole."""
        wl = axis(380.0, 2520.0, 5.0)
        keep = (wl < 1000.0) | (wl > 1100.0)
        out = pipeline(wl[keep], smooth(wl[keep]))
        assert out.row is not None
        ranges = out.row.measured_ranges_nm
        assert len(ranges) == 2
        assert ranges[0][0] == 400.0
        assert ranges[-1][1] == 2500.0
        # last valid grid value 995 nm (bin to 997.5), first valid 1105 nm (bin from 1102.5)
        assert ranges[0][1] == 997.5
        assert ranges[1][0] == 1102.5
        assert out.row.measured_fraction == pytest.approx(
            sum(b - a for a, b in ranges) / 2100.0, rel=1e-12, abs=0
        )
