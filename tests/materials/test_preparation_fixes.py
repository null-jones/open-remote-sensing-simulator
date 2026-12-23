"""WP-1.3i items 1 and 4: sunlit water bands, provider bridges, coarse noise, the relative noise
threshold, spikes, zero pairs, runs of wide steps, matching clip tolerances.

Oracles are written out from the rules: hand-built spectra whose marked samples are known by
construction, seeded noise (``SeedSequence``), and counts taken by hand. Thresholds are derived in
``docs/science/physics/materials.md`` section 4; release counts are in
``test_release_fixes_external``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from missingkit import axis, pipeline, prepared_ok, ranges_of, rejected
from numpy.typing import NDArray

from orss.core import SpectralGrid
from orss.errors import InvalidSelectionError
from orss.materials.processing import (
    MissingReason,
    Rejected,
    assess_pack_row,
    clip_limit,
    coarse_noisy_mask,
    estimate_coarse_noise,
    estimate_noise,
    find_axis_holes,
    find_provider_bridges,
    find_spikes,
    is_sunlit,
    prepare,
    resample_to_grid,
)
from orss.materials.report import ReasonCode
from orss.materials.selection import DEFAULT_SUNLIT_WATER_BANDS_NM, ProcessingOptions


def curve(wavelength_nm: NDArray[np.float64] | float) -> NDArray[np.float64]:
    """A smooth reflectance, 0.3 to 0.55, never straight over 20 nm: curvature of at least
    1e-5 per nm^2 from the second term (0.01 sin(l/30)), so the chord deviation over 20 nm is
    at least 5e-4, far above the bridge tolerance 1e-6."""
    lam = np.asarray(wavelength_nm, dtype=np.float64)
    return 0.42 + 0.1 * np.sin(lam / 230.0) + 0.01 * np.sin(lam / 30.0)


# ------------------------------------------------------------------------ item 1a: water bands


class TestSunlitWaterBands:
    """Item 1(a): in a spectrum measured under sunlight the core water-vapour bands are marked
    ``opaque_atmosphere`` whatever the noise estimate says."""

    def test_bands_are_marked_with_inclusive_limits(self) -> None:
        """Item 1a: 1340-1450 and 1790-1970 nm, ends included, one sample outside each end kept
        (1 nm axis: 111 + 181 samples)."""
        wl = axis(350.0, 2500.0, 1.0)
        prepared = prepared_ok(wl, curve(wl), sunlit=True)
        assert ranges_of(prepared, "opaque_atmosphere") == [(1340.0, 1450.0), (1790.0, 1970.0)]
        assert prepared.marked_samples["opaque_atmosphere"] == 111 + 181
        # the neighbours of the limits are measured (no other mark in this clean spectrum)
        assert {why for *_, why in prepared.missing_ranges_nm} == {"opaque_atmosphere"}

    def test_the_marked_samples_are_missing_in_the_pack_whatever_their_value(self) -> None:
        """Item 1a: values that look perfectly smooth (no noise to find: the provider's smoothing)
        are still dropped: the pack value is NaN inside the bands and the true value outside."""
        wl = axis(350.0, 2500.0, 1.0)
        out = pipeline(wl, curve(wl), sunlit=True)
        grid = out.row.values if out.row is not None else None
        assert grid is not None
        for g in (1350.0, 1400.0, 1450.0, 1800.0, 1900.0, 1965.0):
            assert math.isnan(float(out.values[int((g - 400.0) / 5.0)])), g
        for g in (1300.0, 1500.0, 1750.0, 2000.0):
            assert np.isfinite(out.values[int((g - 400.0) / 5.0)]), g

    def test_not_sunlit_spectra_are_untouched(self) -> None:
        """Item 1a: a laboratory (lamp) spectrum has measured values in the bands: no mark."""
        wl = axis(350.0, 2500.0, 1.0)
        prepared = prepared_ok(wl, curve(wl), sunlit=False)
        assert prepared.missing_ranges_nm == ()
        assert prepared.marked_samples["opaque_atmosphere"] == 0

    def test_bands_are_an_option(self) -> None:
        """Item 1a: ``sunlit_water_bands_nm`` replaces the bands; ``()`` turns the rule off."""
        wl = axis(350.0, 2500.0, 1.0)
        custom = ProcessingOptions(sunlit_water_bands_nm=((900.0, 910.0),))
        prepared = prepared_ok(wl, curve(wl), sunlit=True, options=custom)
        assert ranges_of(prepared, "opaque_atmosphere") == [(900.0, 910.0)]
        off = prepared_ok(
            wl, curve(wl), sunlit=True, options=ProcessingOptions(sunlit_water_bands_nm=())
        )
        assert off.missing_ranges_nm == ()

    def test_default_bands_are_the_documented_convention(self) -> None:
        """Item 1a: the defaults, written out."""
        assert DEFAULT_SUNLIT_WATER_BANDS_NM == ((1340.0, 1450.0), (1790.0, 1970.0))
        assert ProcessingOptions().sunlit_water_bands_nm == DEFAULT_SUNLIT_WATER_BANDS_NM

    def test_band_validation_names_the_field(self) -> None:
        """Item 1a: a malformed band is refused naming ``sunlit_water_bands_nm``."""
        for bad in (((1450.0, 1340.0),), ((1.0, 2.0, 3.0),), "x", ((0.0, 5.0),)):
            with pytest.raises(InvalidSelectionError, match="sunlit_water_bands_nm"):
                ProcessingOptions(sunlit_water_bands_nm=bad)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("light_source", "geometry", "expected"),
        [
            ("sun", "hemispherical_conical", True),
            ("SUN", "biconical", True),  # the stated source decides, whatever the geometry
            (" sun ", "unknown", True),
            ("lamp", "hemispherical_conical", False),
            ("lamp", "biconical", False),
            ("laser", "directional_hemispherical", False),
            (None, "hemispherical_conical", True),  # not stated: the geometry decides
            (None, "hemispherical_directional", True),
            (None, "biconical", False),
            (None, "directional_hemispherical", False),
            (None, "unknown", False),
        ],
    )
    def test_is_sunlit_rule(self, light_source: str | None, geometry: str, expected: bool) -> None:
        """Item 1a: the rule that decides which spectra were measured under sunlight."""
        assert is_sunlit(light_source, geometry) is expected

    def test_a_marked_band_does_not_count_as_valid_samples(self) -> None:
        """Item 1a: ``min_source_samples`` counts samples left after the band marks."""
        wl = axis(1340.0, 1460.0, 1.0)  # 121 samples, 111 of them in the band: 10 left
        grid = SpectralGrid.regular(1340.0, 1460.0, 10.0)
        ok = pipeline(
            wl, curve(wl), sunlit=True, grid=grid, options=ProcessingOptions(min_source_samples=10)
        )
        assert ok.prepared is not None
        short = rejected(
            wl, curve(wl), sunlit=True, grid=grid, options=ProcessingOptions(min_source_samples=11)
        )
        assert short.reason is ReasonCode.TOO_FEW_SAMPLES


# --------------------------------------------------------------------- item 1b: provider bridges


class TestProviderBridges:
    """Item 1(b): a run on one straight line, wider than the gap limit, is a provider's
    interpolation (``interpolated_by_provider``)."""

    @staticmethod
    def with_line(start: float, stop: float, step: float = 1.0) -> tuple[NDArray, NDArray]:
        wl = axis(350.0, 2500.0, step)
        values = curve(wl)
        inside = (wl >= start) & (wl <= stop)
        a, b = float(curve(start)), float(curve(stop))
        values[inside] = a + (b - a) * (wl[inside] - start) / (stop - start)
        return wl, values

    def test_interior_samples_of_a_long_straight_line_are_marked_anchors_stay(self) -> None:
        """Item 1b: a line from 1200 to 1260 nm (anchors measured): samples 1201..1259 are
        ``interpolated_by_provider``; 1200 and 1260 are not (59 samples)."""
        wl, values = self.with_line(1200.0, 1260.0)
        mask = find_provider_bridges(
            wl, values.astype(np.float32).astype(np.float64), 10.0, 1e-6, 20.0
        )
        assert (
            np.flatnonzero(mask).tolist() == np.flatnonzero((wl > 1200.0) & (wl < 1260.0)).tolist()
        )
        prepared = prepared_ok(wl, values)
        assert ranges_of(prepared, "interpolated_by_provider") == [(1201.0, 1259.0)]
        assert prepared.marked_samples["interpolated_by_provider"] == 59

    def test_a_bridge_is_not_filled(self) -> None:
        """Item 1b: the 60 nm bridge is wider than ``max_gap_nm``: the pack is NaN inside."""
        wl, values = self.with_line(1200.0, 1260.0)
        out = pipeline(wl, values)
        assert math.isnan(float(out.values[int((1230.0 - 400.0) / 5.0)]))
        assert np.isfinite(out.values[int((1190.0 - 400.0) / 5.0)])

    def test_width_boundaries(self) -> None:
        """Item 1b: anchors 19 nm apart are not a bridge (``bridge_min_width_nm`` 20); 20 nm
        apart are; with the width option at 0 the gap limit (10 nm: anchors 11 apart) decides."""
        for width, marked in ((19.0, False), (20.0, True)):
            wl, values = self.with_line(1200.0, 1200.0 + width)
            assert find_provider_bridges(wl, values, 10.0, 1e-6, 20.0).any() is np.bool_(marked), (
                width
            )
        wl, values = self.with_line(1200.0, 1210.0)  # 9 interior samples, anchors 10 apart
        assert not find_provider_bridges(wl, values, 10.0, 1e-6, 0.0).any()  # not wider than 10
        wl, values = self.with_line(1200.0, 1211.0)
        assert find_provider_bridges(wl, values, 10.0, 1e-6, 0.0).any()

    def test_at_least_three_interior_samples(self) -> None:
        """Item 1b: 10 nm data, anchors 20 nm apart: two interior samples are no bridge, three
        (anchors 40 nm apart... here 4 steps) are."""
        wl = axis(1000.0, 1200.0, 10.0)
        values = curve(wl)
        # anchors 1090 and 1130: interior 1100, 1110, 1120 -> three: a bridge

        def line(lo: float, hi: float) -> NDArray[np.float64]:
            return np.interp(
                wl[(wl >= lo) & (wl <= hi)], [lo, hi], [values[wl == lo][0], values[wl == hi][0]]
            )

        three = values.copy()
        three[(wl >= 1090.0) & (wl <= 1130.0)] = line(1090.0, 1130.0)
        assert find_provider_bridges(wl, three, 10.0, 1e-6, 20.0).sum() == 3
        two_only = values.copy()
        two_only[(wl >= 1090.0) & (wl <= 1120.0)] = line(1090.0, 1120.0)
        assert not find_provider_bridges(wl, two_only, 10.0, 1e-6, 20.0).any()

    def test_the_residual_tolerance(self) -> None:
        """Item 1b: one sample of the line displaced by 5e-6 is on the line at tolerance 1e-5
        and off it at 1e-6; displaced by 2e-6 it is off at 1e-6 only ... both sides of the
        threshold."""
        wl, values = self.with_line(1200.0, 1260.0)
        bumped = values.copy()
        bumped[wl == 1230.0] += 5.0e-6
        assert find_provider_bridges(wl, bumped, 10.0, 1e-5, 20.0).any()
        mask = find_provider_bridges(wl, bumped, 10.0, 1e-6, 20.0)
        # split at the displaced sample: two pieces of 29 nm, each still a bridge (20 nm wide)
        assert not mask[wl == 1230.0].any()
        assert mask[wl == 1215.0].all()
        assert mask[wl == 1245.0].all()

    def test_off_when_the_tolerance_is_zero(self) -> None:
        """Item 1b: ``bridge_max_residual=0`` marks nothing."""
        wl, values = self.with_line(1200.0, 1260.0)
        assert not find_provider_bridges(wl, values, 10.0, 0.0, 20.0).any()
        prepared = prepared_ok(wl, values, options=ProcessingOptions(bridge_max_residual=0.0))
        assert ranges_of(prepared, "interpolated_by_provider") == []

    def test_genuine_curvature_is_not_a_bridge(self) -> None:
        """Item 1b: a smooth curve is not marked: a parabola with curvature 4e-6 per nm^2 (chord
        deviation over 20 nm: 2e-4, 200 times the tolerance) and the real-valued ``curve``."""
        wl = axis(1000.0, 1200.0, 1.0)
        parabola = 0.3 + 2.0e-6 * (wl - 1100.0) ** 2
        assert not find_provider_bridges(wl, parabola, 10.0, 1e-6, 20.0).any()
        assert not find_provider_bridges(wl, curve(wl), 10.0, 1e-6, 20.0).any()

    def test_a_missing_sample_ends_a_chain(self) -> None:
        """Item 1b: a straight line interrupted by a NaN is two chains: a 15 nm line on each
        side of the NaN is no bridge (each below 20 nm) though together they span 31 nm."""
        wl = axis(1000.0, 1100.0, 1.0)
        values = 0.3 + 0.001 * (wl - 1000.0)
        values[wl == 1050.0] = np.nan
        values[wl < 1035.0] += 0.01 * np.sin(wl[wl < 1035.0])
        values[wl > 1065.0] += 0.01 * np.sin(wl[wl > 1065.0])
        assert not find_provider_bridges(wl, values, 10.0, 1e-6, 20.0).any()

    def test_constant_plateau_is_a_bridge(self) -> None:
        """Item 1b: identical values over 30 nm (slope 0) are a straight line too."""
        wl = axis(1000.0, 1100.0, 1.0)
        values = curve(wl)
        values[(wl >= 1040.0) & (wl <= 1070.0)] = 0.5
        mask = find_provider_bridges(wl, values, 10.0, 1e-6, 20.0)
        assert (
            np.flatnonzero(mask).tolist() == np.flatnonzero((wl > 1040.0) & (wl < 1070.0)).tolist()
        )


# ------------------------------------------------------------------ items 1c and 1d: noise


def noisy_spectrum(
    step_nm: float,
    sd: float,
    seed: int,
    level: float = 0.3,
    band: tuple[float, float] = (1500.0, 1700.0),
) -> tuple[NDArray, NDArray]:
    """``level`` plus a gentle ripple plus white noise of sd ``sd`` inside ``band`` only."""
    wl = axis(350.0, 2500.0, step_nm)
    values = level + 0.01 * np.sin(wl / 100.0)
    rng = np.random.default_rng(np.random.SeedSequence(20261221, spawn_key=(seed,)))
    inside = (wl >= band[0]) & (wl <= band[1])
    values[inside] += rng.normal(0.0, sd, int(inside.sum()))
    return wl, values


class TestCoarseNoise:
    """Item 1(c): noise is also estimated at a lag of 10 nm, so that data sampled every 10 nm and
    data interpolated from a coarser native step are screened."""

    def test_ten_nm_data_with_noise_is_screened(self) -> None:
        """Item 1c: a 10 nm axis with white noise sd 0.03 in 1300-1800 nm: flagged there (inside
        the band widened by half a 150 nm window), nowhere else; the fine screen sees nothing, and
        with the coarse screen off nothing is flagged."""
        wl, values = noisy_spectrum(10.0, 0.03, 0, band=(1300.0, 1800.0))
        _, fine = estimate_noise(wl, values, 2.0)
        assert np.isnan(fine).all()
        noisy = ranges_of(prepared_ok(wl, values), "noisy")
        assert noisy
        assert all(lo >= 1250.0 and hi <= 1850.0 for lo, hi in noisy), noisy
        for g in np.arange(1420.0, 1661.0, 10.0):
            assert any(lo <= g <= hi for lo, hi in noisy), g
        off = ProcessingOptions(coarse_noise_lag_nm=0.0)
        assert ranges_of(prepared_ok(wl, values, options=off), "noisy") == []

    def test_data_interpolated_from_a_coarse_step_are_screened(self) -> None:
        """Item 1c: noise sampled at 5 nm and linearly interpolated to 1 nm (a provider's
        resampling): the 1 nm cubic estimate is far below the threshold 0.002 times... not above
        0.01, the coarse screen flags the band."""
        native, values5 = noisy_spectrum(5.0, 0.03, 1, band=(1300.0, 1800.0))
        wl = axis(350.0, 2500.0, 1.0)
        values = np.interp(wl, native, values5)
        ks, fine = estimate_noise(wl, values, 2.0)
        in_band = (ks * 25.0 >= 1400.0) & (ks * 25.0 <= 1700.0)
        assert np.nanmax(fine[in_band]) < 0.012  # the cubic sees a tenth of the 0.03 noise
        noisy = ranges_of(prepared_ok(wl, values), "noisy")
        assert noisy
        assert all(lo >= 1250.0 and hi <= 1850.0 for lo, hi in noisy), noisy
        assert any(lo <= 1550.0 <= hi for lo, hi in noisy)

    def test_white_noise_estimate_and_scale_ratios(self) -> None:
        """Item 1c: white noise sd 0.02: the estimate is sd within 15 %, both ratios are near 1
        (20 renders, seeds from SeedSequence(7); the mean of 100+ windows per render)."""
        wl = axis(400.0, 2500.0, 1.0)
        sigmas, ups, downs = [], [], []
        for child in np.random.SeedSequence(7).spawn(20):
            rng = np.random.default_rng(child)
            _, s, up, down, _ = estimate_coarse_noise(
                wl, 0.3 + rng.normal(0.0, 0.02, wl.size), 10.0
            )
            sigmas.append(np.nanmean(s)), ups.append(np.nanmean(up)), downs.append(np.nanmean(down))
        assert np.mean(sigmas) == pytest.approx(0.02, rel=0.15, abs=0)
        assert np.mean(ups) == pytest.approx(1.0, rel=0.15, abs=0)
        assert np.mean(downs) == pytest.approx(1.0, rel=0.15, abs=0)

    def test_a_smooth_feature_has_ratios_near_four(self) -> None:
        """Item 1c: a Gaussian of FWHM 60 nm sampled every 1 nm: its second differences grow with
        the lag squared (the analytic ratio is 4 for lags much below its width)."""
        wl = axis(1000.0, 1400.0, 1.0)
        sigma = 60.0 / 2.355
        values = 0.5 - 0.3 * np.exp(-((wl - 1200.0) ** 2) / (2.0 * sigma**2))
        _, _, up, down, _ = estimate_coarse_noise(wl, values, 5.0)
        finite = np.isfinite(up) & np.isfinite(down)
        assert finite.any()
        centre = np.nanmedian(down[finite])
        assert 3.0 < centre < 4.5

    @pytest.mark.parametrize("step_nm", [1.0, 5.0, 10.0])
    def test_real_narrow_features_are_not_flagged(self, step_nm: float) -> None:
        """Item 1c: a doublet of two Gaussians (FWHM 20 nm, 0.15 deep, 40 nm apart: a kaolinite-,
        alunite- or muscovite-like pair, wider than the sampling at 10 nm), the red edge (logistic,
        slope 0.01 per nm) and a 0.1 deep Gaussian of FWHM 10 nm are flagged nowhere."""
        wl = axis(350.0, 2500.0, step_nm)
        values = 0.45 + 0.02 * np.sin(wl / 300.0)
        for centre, depth, fwhm in (
            (2165.0, 0.15, 20.0),
            (2205.0, 0.15, 20.0),
            (1000.0, 0.1, 20.0),
        ):
            values = values - depth * np.exp(-((wl - centre) ** 2) / (2.0 * (fwhm / 2.355) ** 2))
        values = values + 0.4 / (1.0 + np.exp(-(wl - 720.0) / 8.0))
        values = np.clip(values, 0.0, 1.0)
        prepared = prepared_ok(wl, values / 1.4)
        assert ranges_of(prepared, "noisy") == []
        assert ranges_of(prepared, "spike") == []

    def test_option_off_and_validation(self) -> None:
        """Item 1c: ``coarse_noise_lag_nm`` 0 is off; a negative or huge lag is refused."""
        for bad in (-1.0, 101.0):
            with pytest.raises(InvalidSelectionError, match="coarse_noise_lag_nm"):
                ProcessingOptions(coarse_noise_lag_nm=bad)

    def test_the_noise_estimate_of_coarse_data_is_recorded(self) -> None:
        """Item 1c: where the fine estimate does not exist the coarse one fills
        ``noise_sigma_median``."""
        wl, values = noisy_spectrum(10.0, 0.03, 2, band=(1300.0, 1800.0))
        prepared = prepared_ok(wl, values)
        assert prepared.noise_sigma_max is not None
        assert prepared.noise_sigma_max > 0.01


class TestRelativeNoiseThreshold:
    """Item 1(d): a window is noisy only if its noise also exceeds about 1 % of the reflectance."""

    def test_noise_below_one_percent_of_a_bright_spectrum_is_kept(self) -> None:
        """Item 1d: sd 0.003 on a level of 0.6 (0.5 %): above 0.002 but below 1 %: not flagged;
        with ``noise_relative_threshold=0`` (the old rule) it is."""
        wl, values = noisy_spectrum(1.0, 0.003, 3, level=0.6)
        assert ranges_of(prepared_ok(wl, values), "noisy") == []
        old = ProcessingOptions(noise_relative_threshold=0.0, coarse_noise_lag_nm=0.0)
        assert ranges_of(prepared_ok(wl, values, options=old), "noisy") != []

    def test_the_same_noise_on_a_dark_spectrum_is_flagged(self) -> None:
        """Item 1d: sd 0.003 on a level of 0.2 (1.5 %) is above both thresholds."""
        wl, values = noisy_spectrum(1.0, 0.003, 4, level=0.2)
        assert ranges_of(prepared_ok(wl, values), "noisy") != []

    def test_both_conditions_are_needed(self) -> None:
        """Item 1d: noise 0.0015 on a level of 0.02 (7.5 %): above the relative threshold, below
        the absolute 0.002: not flagged."""
        wl, values = noisy_spectrum(1.0, 0.0015, 5, level=0.02)
        assert ranges_of(prepared_ok(wl, values), "noisy") == []

    def test_option_validation(self) -> None:
        """Item 1d: the relative threshold is in [0, 1)."""
        for bad in (-0.1, 1.0):
            with pytest.raises(InvalidSelectionError, match="noise_relative_threshold"):
                ProcessingOptions(noise_relative_threshold=bad)


# ------------------------------------------------------------------------- item 4: residuals


class TestWideStepRuns:
    """Item 4(a): a run of wide steps is a hole, however long (its own steps are not the 'local
    median step')."""

    def mixed_axis(self, run_steps: int, step: float = 30.0) -> NDArray[np.float64]:
        fine = np.arange(350.0, 1000.0 + 0.5, 1.0)
        coarse = 1000.0 + step * np.arange(1, run_steps + 1)
        tail = np.arange(coarse[-1] + 1.0, 2500.0 + 0.5, 1.0)
        return np.concatenate([fine, coarse, tail])

    @pytest.mark.parametrize("run_steps", [1, 2, 3, 5, 6, 7, 12])
    def test_every_step_of_a_run_of_wide_steps_is_a_hole(self, run_steps: int) -> None:
        """Item 4a: ``run_steps`` consecutive 30 nm steps in a 1 nm axis (three, five, six, seven
        and twelve: the reviewer's 'six or more escape' and 'three are holes' mutants)."""
        wl = self.mixed_axis(run_steps)
        holes = find_axis_holes(wl, 10.0)
        first = int(np.flatnonzero(wl == 1000.0)[0])
        assert holes.tolist() == list(range(first, first + run_steps))

    def test_the_reviewers_example_a_dip_in_a_sparse_run_is_not_invented(self) -> None:
        """Item 4a: 1 nm axis with an absorption at 1000 nm (true value 0.10) and 30 nm steps from
        1000 to 1180: the pack value at 1075 (inside the run) is NaN, not the 0.35 that
        interpolation across the run gave."""
        wl = self.mixed_axis(6)
        values = 0.35 + 0.0 * wl
        values[wl == 1000.0] = 0.10
        values += 0.01 * np.sin(wl / 7.0)
        out = pipeline(wl, values)
        assert math.isnan(float(out.values[int((1075.0 - 400.0) / 5.0)]))
        assert len(ranges_of(out.prepared, "axis_hole")) == 6  # type: ignore[arg-type]

    def test_a_coarse_end_segment_is_not_a_hole(self) -> None:
        """Item 4a: ECOSTRESS-like axis: 2 nm to 800 nm, then 86 steps of 20 nm to the end: the
        run touches the end of the axis and is the instrument's sampling."""
        wl = np.concatenate([np.arange(380.0, 800.0, 2.0), 800.0 + 20.0 * np.arange(0, 86)])
        assert find_axis_holes(wl, 10.0).size == 0

    def test_a_uniformly_coarse_axis_has_no_holes_but_an_omission_is_one(self) -> None:
        """Item 4a: all steps 15 nm: none; 60 nm omitted from it: one."""
        wl = np.arange(350.0, 2500.0, 15.0)
        assert find_axis_holes(wl, 10.0).size == 0
        omitted = wl[(wl < 1000.0) | (wl > 1060.0)]
        assert find_axis_holes(omitted, 10.0).size == 1

    def test_the_ratio_boundary(self) -> None:
        """Item 4a: in an 8 nm axis a 20 nm step is exactly 2.5 times the step: not a hole;
        20.5 nm is."""
        for step, expected in ((20.0, 0), (20.5, 1)):
            wl = np.concatenate([8.0 * np.arange(0, 30), 232.0 + step + 8.0 * np.arange(0, 30)])
            assert find_axis_holes(wl, 10.0).size == expected, step


class TestSpikes:
    """Item 4(b): isolated outliers are marked ``spike``."""

    def test_isolated_spikes_on_five_percent_of_the_samples(self) -> None:
        """Item 4b: +0.25 on 5 % of the samples (seeded positions, never adjacent): each is
        marked ``spike`` and only those; the noise screen alone marks none of them."""
        wl = axis(400.0, 2400.0, 1.0)
        values = curve(wl)
        rng = np.random.default_rng(np.random.SeedSequence(20261222))
        # every 20th sample (5 %), jittered by 0 to 3 samples: isolated, 2.5 per 50 nm window
        chosen = np.arange(10, wl.size - 10, 20) + rng.integers(
            0, 4, size=(wl.size - 20 + 19) // 20
        )
        values[chosen] += 0.25
        off = prepared_ok(
            wl, values, options=ProcessingOptions(spike_sigma=0.0, coarse_noise_lag_nm=0.0)
        )
        assert ranges_of(off, "spike") == []
        assert ranges_of(off, "noisy") == []
        prepared = prepared_ok(wl, values)
        assert prepared.marked_samples["spike"] == chosen.size
        assert ranges_of(prepared, "spike") == [(float(wl[i]), float(wl[i])) for i in chosen]
        mask = find_spikes(
            wl,
            values.astype(np.float32).astype(np.float64),
            2.0,
            sigma_factor=8.0,
            min_amplitude=0.03,
        )
        assert np.flatnonzero(mask).tolist() == chosen.tolist()

    def test_marked_spikes_are_filled_and_the_pack_value_is_the_true_one(self) -> None:
        """Item 4b: a single-sample spike is marked then filled from its neighbours (a 2 nm
        bracket): the pack value equals the smooth value, not smooth + 0.25."""
        wl = axis(400.0, 2400.0, 1.0)
        values = curve(wl)
        values[wl == 1000.0] += 0.25
        prepared = prepared_ok(wl, values)
        assert prepared.filled_ranges_nm == ((999.0, 1001.0),)
        out = pipeline(wl, values)
        assert out.values[int((1000.0 - 400.0) / 5.0)] == pytest.approx(
            float(curve(1000.0)), rel=0, abs=2e-3
        )

    @pytest.mark.parametrize("amplitude", [0.02, 0.029])
    def test_small_departures_are_not_spikes(self, amplitude: float) -> None:
        """Item 4b: below ``spike_min_amplitude`` (0.03) a sample is not a spike however many
        robust sigmas it is (the smooth spectrum has sigma 1e-6)."""
        wl = axis(400.0, 2400.0, 1.0)
        values = curve(wl)
        values[wl == 1000.0] += amplitude
        assert ranges_of(prepared_ok(wl, values), "spike") == []

    def test_amplitude_boundary(self) -> None:
        """Item 4b: 0.05 above (the cubic residual of the sample is the full 0.05) is a spike."""
        wl = axis(400.0, 2400.0, 1.0)
        values = curve(wl)
        values[wl == 1000.0] += 0.05
        assert ranges_of(prepared_ok(wl, values), "spike") == [(1000.0, 1000.0)]

    def test_a_step_edge_is_not_a_spike(self) -> None:
        """Item 4b: a jump of 0.2 between two plateaus (a detector splice) departs from one
        neighbour only: the sample at the edge is not isolated."""
        wl = axis(400.0, 2400.0, 1.0)
        values = curve(wl)
        values[wl >= 1000.0] += 0.2
        assert ranges_of(prepared_ok(wl, values), "spike") == []

    def test_a_narrow_real_feature_is_not_a_spike(self) -> None:
        """Item 4b: a Gaussian of FWHM 6 nm and depth 0.2 sampled every 1 nm: its centre sample
        departs from the cubic of its neighbours by about 0.01, below 0.03."""
        wl = axis(400.0, 2400.0, 1.0)
        values = curve(wl) - 0.2 * np.exp(-((wl - 1000.0) ** 2) / (2.0 * (6.0 / 2.355) ** 2))
        assert ranges_of(prepared_ok(wl, values), "spike") == []

    def test_only_the_largest_residual_of_a_cluster_is_marked(self) -> None:
        """Item 4b: a spike also bends the cubics of its neighbours; the neighbours are not
        marked."""
        wl = axis(400.0, 2400.0, 1.0)
        values = curve(wl)
        values[wl == 1500.0] -= 0.3
        mask = find_spikes(wl, values, 2.0, sigma_factor=8.0, min_amplitude=0.03)
        assert np.flatnonzero(mask).tolist() == [int(np.flatnonzero(wl == 1500.0)[0])]

    def test_coarse_sampling_is_not_tested(self) -> None:
        """Item 4b: with steps above ``noise_max_step_nm`` (2 nm) no cubic fit exists: a lone
        outlier on a 5 nm axis is left to the coarse noise screen (and is not marked here)."""
        wl = axis(400.0, 2400.0, 5.0)
        values = curve(wl)
        values[wl == 1000.0] += 0.25
        assert not find_spikes(wl, values, 2.0, sigma_factor=8.0, min_amplitude=0.03).any()

    def test_an_out_of_range_sample_is_not_also_a_spike(self) -> None:
        """Item 4b: a sample marked ``out_of_range`` is not marked a second time."""
        wl = axis(400.0, 2400.0, 1.0)
        values = curve(wl)
        values[wl == 1000.0] = 2.0
        prepared = prepared_ok(wl, values)
        assert ranges_of(prepared, "out_of_range") == [(1000.0, 1000.0)]
        assert ranges_of(prepared, "spike") == []

    def test_option_validation(self) -> None:
        """Item 4b: negative options are refused naming the field."""
        with pytest.raises(InvalidSelectionError, match="spike_sigma"):
            ProcessingOptions(spike_sigma=-1.0)
        with pytest.raises(InvalidSelectionError, match="spike_min_amplitude"):
            ProcessingOptions(spike_min_amplitude=-0.1)
        with pytest.raises(InvalidSelectionError, match="zero_pair_min_median"):
            ProcessingOptions(zero_pair_min_median=-0.1)
        with pytest.raises(InvalidSelectionError, match="bridge_max_residual"):
            ProcessingOptions(bridge_max_residual=-1e-6)
        with pytest.raises(InvalidSelectionError, match="bridge_min_width_nm"):
            ProcessingOptions(bridge_min_width_nm=-1.0)


class TestClipTolerances:
    """Item 4(d): ``prepare`` and ``assess_pack_row`` use one tolerance."""

    GRID = SpectralGrid.regular(500.0, 600.0, 1.0)  # the sample at 550 nm is a grid point
    # (the spectrum is a smooth curve, so a single sample at 1.02 is the only one at the limit)

    def run(self, excess: float) -> object:
        wl = axis(480.0, 620.0, 1.0)  # 141 samples: one out of range is 0.7 %
        values = curve(wl) * 0.5
        values[wl == 550.0] = 1.02 + excess  # an isolated sample at the tolerance
        options = ProcessingOptions(spike_sigma=0.0, coarse_noise_lag_nm=0.0)
        prepared = prepare(wl, values, grid=self.GRID, coverage_nm=None, options=options)
        assert not isinstance(prepared, Rejected), prepared
        resampled = resample_to_grid(prepared.grid, prepared.values[None, :], self.GRID)[0][0]
        return prepared, assess_pack_row(resampled, self.GRID, options)

    def test_clip_limit_is_the_tolerance_with_its_relative_slack(self) -> None:
        """Item 4d: ``clip_limit`` = 0.02 (1 + 1e-9)."""
        assert clip_limit(ProcessingOptions()) == pytest.approx(
            0.02 * (1.0 + 1e-9), rel=1e-15, abs=0
        )

    def test_a_sample_between_the_two_old_limits_is_clipped_not_an_internal_error(self) -> None:
        """Item 4d: 1.02 + 1e-11 lies between ``tol + 1e-12`` and ``tol (1 + 1e-9)`` (= tol +
        2e-11): ``prepare`` keeps it, and ``assess_pack_row`` used to raise ``MaterialError``;
        now the pack value is clipped to 1."""
        prepared, row = self.run(1e-11)
        assert ranges_of(prepared, "out_of_range") == []  # type: ignore[arg-type]
        assert not isinstance(row, Rejected)
        assert row.clipped_samples == 1  # type: ignore[attr-defined]
        assert row.values.max() == 1.0  # type: ignore[attr-defined]

    def test_a_sample_beyond_the_limit_is_marked_missing(self) -> None:
        """Item 4d: 1.02 + 3e-11 is beyond the limit (tol + 2.04e-11): marked ``out_of_range``."""
        prepared, _ = self.run(3e-11)
        assert ranges_of(prepared, "out_of_range") == [(550.0, 550.0)]  # type: ignore[arg-type]


class TestOutOfRangeFractionBoundary:
    """Item 4: exactly ``max_out_of_range_fraction`` (5 %) of the finite samples out of range is
    admitted, one more is refused."""

    def spectrum(self, n_out: int) -> tuple[NDArray, NDArray]:
        wl = axis(400.0, 599.0, 1.0)  # 200 samples in the pack range
        values = curve(wl) * 0.8
        positions = np.arange(3, 3 + 4 * n_out, 4)  # isolated: marked missing, not clipped
        values[positions] = 1.5
        return wl, values

    def test_ten_of_200_is_admitted_and_eleven_refused(self) -> None:
        """Item 4: 10 / 200 = 5 % exactly: admitted (the ten samples are marked); 11 / 200 is
        refused as ``out_of_range``."""
        grid = SpectralGrid.regular(400.0, 599.0, 1.0)
        wl, values = self.spectrum(10)
        out = pipeline(wl, values, grid=grid, options=ProcessingOptions(min_source_samples=2))
        assert out.prepared is not None
        assert out.prepared.marked_samples["out_of_range"] == 10
        wl, values = self.spectrum(11)
        refusal = rejected(wl, values, grid=grid, options=ProcessingOptions(min_source_samples=2))
        assert refusal.reason is ReasonCode.OUT_OF_RANGE
        assert "11 of 200" in refusal.detail


class TestNoiseWindowSize:
    """The noise estimate needs ``NOISE_MIN_RESIDUALS`` (12) usable samples in a window."""

    def test_eleven_residuals_give_no_estimate_and_twelve_give_one(self) -> None:
        """Item 4 (surviving mutant): on a 4 nm axis the window of segment 2 ([37.5, 87.5] nm)
        holds the samples at 40, 44, ..., 84: twelve residuals: an estimate. Remove one sample:
        eleven: NaN."""
        wl = np.arange(0.0, 200.0, 4.0)
        rng = np.random.default_rng(np.random.SeedSequence(99))
        values = 0.3 + rng.normal(0.0, 0.01, wl.size)
        ks, sigma = estimate_noise(wl, values, 4.0)
        segment = int(np.flatnonzero(ks == 2)[0])
        assert np.isfinite(sigma[segment])
        dropped = values.copy()
        dropped[wl == 60.0] = np.nan
        _, sigma = estimate_noise(wl, dropped, 4.0)
        assert np.isnan(sigma[segment])

    def test_a_window_with_eight_usable_samples_gets_no_estimate(self) -> None:
        """Item 4 (surviving mutant): a 6 nm axis: the window holds eight samples: NaN."""
        wl = np.arange(0.0, 300.0, 6.0)
        values = 0.3 + np.random.default_rng(np.random.SeedSequence(98)).normal(0.0, 0.01, wl.size)
        _, sigma = estimate_noise(wl, values, 6.0)
        assert np.isnan(sigma[1:-1]).all()


class TestMissingReasonVocabulary:
    def test_new_reasons_are_the_documented_strings(self) -> None:
        """Items 1 and 4: the reason strings written to the pack."""
        assert MissingReason.OPAQUE_ATMOSPHERE == "opaque_atmosphere"
        assert MissingReason.INTERPOLATED_BY_PROVIDER == "interpolated_by_provider"
        assert MissingReason.SPIKE == "spike"


class TestCoarseDecision:
    """Item 1(c): the decision on the windows of the coarse screen, with its boundaries."""

    OPTIONS = ProcessingOptions()  # noise 0.002 (x6 = 0.012), relative 0.01 (x3 = 0.03)

    def decide(self, sigma: float, up: float, down: float, level: float = 0.3) -> bool:
        mask = coarse_noisy_mask(
            np.array([sigma]), np.array([up]), np.array([down]), np.array([level]), self.OPTIONS
        )
        return bool(mask[0])

    def test_up_ratio_limits_with_and_without_the_finer_lag(self) -> None:
        """Item 1c: with a finer-lag ratio (finite) the up-ratio limit is 1.5; where the data
        are too coarse for it (NaN) the limit is 1.25 (a 10 nm dickite doublet has 1.36)."""
        assert self.decide(0.02, 1.49, 1.0)
        assert not self.decide(0.02, 1.51, 1.0)
        assert self.decide(0.02, 1.24, float("nan"))
        assert not self.decide(0.02, 1.26, float("nan"))
        assert not self.decide(0.02, 1.36, float("nan"))

    def test_down_ratio_limit(self) -> None:
        """Item 1c: a finer-lag ratio of 1.5 or more is a feature."""
        assert self.decide(0.02, 1.0, 1.49)
        assert not self.decide(0.02, 1.0, 1.51)

    def test_absolute_and_relative_thresholds(self) -> None:
        """Item 1c: sigma above 0.012 (6 x 0.002) and above 3 % of the level."""
        assert self.decide(0.0121, 1.0, 1.0, level=0.3)
        assert not self.decide(0.0119, 1.0, 1.0, level=0.3)
        assert self.decide(0.0301, 1.0, 1.0, level=1.0)  # 3 % of 1.0
        assert not self.decide(0.0299, 1.0, 1.0, level=1.0)

    def test_nan_is_never_noisy(self) -> None:
        """Item 1c: no estimate, no flag."""
        nan = float("nan")
        assert not self.decide(nan, 1.0, 1.0)
        assert not self.decide(0.02, nan, nan)

    def test_a_monotone_staircase_is_not_a_spike(self) -> None:
        """Item 4b: ``..., 0.3, 0.3, 0.4, 0.6, 0.7, 0.7, ...`` (a smooth rise): the sample 0.6
        has the largest cubic residual (0.033, above the amplitude 0.03) and departs from its
        neighbours by 0.2 and 0.1, but in opposite directions (up from 0.4, down from 0.7): it
        is not isolated, so it is not a spike. (Mutant: without the same-direction test it is.)"""
        wl = axis(1000.0, 1100.0, 1.0)
        values = np.where(wl < 1050.0, 0.3, 0.7)
        values[wl == 1050.0] = 0.4
        values[wl == 1051.0] = 0.6
        values = values + 1e-5 * np.sin(wl)
        assert not find_spikes(wl, values, 2.0, sigma_factor=8.0, min_amplitude=0.03).any()
