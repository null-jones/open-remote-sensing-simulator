"""Tests for orss.materials.processing (WP-1.3b, acceptance criteria 4 to 7).

Oracles are independent of the code under test: an analytic reflectance function, straight-line
interpolation written out by hand, ``scipy.integrate.quad`` for bin averages, and the
interpolation error bound h^2 max|f''| / 8.

Stored spectra are float32 (as in OpenSpecLib), so every helper here casts to float32 first;
oracles are then computed from those stored values or compared with a stated float32 allowance.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray
from scipy.integrate import quad

from orss.core import SpectralGrid, interpolate_array, rebin_array
from orss.errors import InvalidPhysicalInputError, UnusableAxisError
from orss.materials.processing import (
    INTERPOLATE,
    REBIN,
    Prepared,
    Rejected,
    axis_to_nm,
    prepare,
)
from orss.materials.report import ReasonCode
from orss.materials.selection import ProcessingOptions

HYPOTHESIS = settings(max_examples=80, deadline=None, database=None, derandomize=True)

GRID = SpectralGrid.regular(400.0, 800.0, 10.0)
GRID_STEP_NM = 10.0
NM_PER_CM = 1.0e7  # lambda_nm = 1e7 / wavenumber_cm1 (definition of the unit)

# rho(lambda) = 0.45 + 0.2 sin(lambda / 200 nm) + 1e-4 (lambda - 400 nm) / nm: stays in
# [0.25, 0.86] for 300 to 2500 nm. Analytic derivatives, used for the error bounds below:
#   |rho'|  <= 0.2 / 200 + 1e-4  = 1.1e-3 per nm
#   |rho''| <= 0.2 / 200**2      = 5e-6 per nm^2
RHO_D1_MAX = 0.2 / 200.0 + 1.0e-4
RHO_D2_MAX = 0.2 / 200.0**2
# float32 storage rounds a value in [0.25, 0.86] by at most 2^-24 relative.
FLOAT32_ABS = 0.9 * 2.0**-24


def rho(wavelength_nm: NDArray[np.float64] | float) -> NDArray[np.float64]:
    """The analytic reflectance used as the independent oracle."""
    lam = np.asarray(wavelength_nm, dtype=np.float64)
    return 0.45 + 0.2 * np.sin(lam / 200.0) + 1.0e-4 * (lam - 400.0)


def source_axis(step_nm: float, start_nm: float = 380.0, stop_nm: float = 820.0) -> NDArray:
    """A regular nm axis from start to stop inclusive. Steps used are exact in binary."""
    count = round((stop_nm - start_nm) / step_nm)
    return start_nm + step_nm * np.arange(count + 1, dtype=np.float64)


def run(
    wavelength: NDArray,
    values: NDArray,
    *,
    unit: str = "nm",
    options: ProcessingOptions | None = None,
    grid: SpectralGrid = GRID,
    coverage_nm: tuple[float, float] | None = None,
    quantity: str = "reflectance",
) -> Prepared | Rejected:
    """axis_to_nm then prepare, as ``materials.build`` does, with float32 stored values."""
    axis, data = axis_to_nm(
        np.asarray(wavelength, dtype=np.float64), np.asarray(values, dtype=np.float32), unit,
        quantity,
    )  # fmt: skip
    return prepare(
        axis,
        data,
        grid=grid,
        coverage_nm=coverage_nm or (grid.start_nm, grid.stop_nm),
        options=options or ProcessingOptions(),
        grid_min_step_nm=float(np.diff(grid.wavelength_nm).min()),
    )


def run_ok(*args: object, **kwargs: object) -> Prepared:
    result = run(*args, **kwargs)  # type: ignore[arg-type]
    assert isinstance(result, Prepared), result
    return result


def run_rejected(*args: object, **kwargs: object) -> Rejected:
    result = run(*args, **kwargs)  # type: ignore[arg-type]
    assert isinstance(result, Rejected), result
    return result


def resample(prepared: Prepared, grid: SpectralGrid = GRID) -> NDArray[np.float64]:
    """Resample as ``materials.build`` does: the method named in the record, with orss.core."""
    function = rebin_array if prepared.method == REBIN else interpolate_array
    return function(prepared.values, prepared.grid, grid)


def smooth_case(step_nm: float = 5.0) -> tuple[NDArray, NDArray]:
    axis = source_axis(step_nm)
    return axis, rho(axis)


# ------------------------------------------------------------------------------------ AC4


class TestAxisUnits:
    """WP-1.3 AC4."""

    def test_nm_um_and_cm1_give_the_same_prepared_spectrum(self) -> None:
        """WP-1.3 AC4: the same samples given in nm, um and cm^-1 prepare identically."""
        axis_nm, values = smooth_case(5.0)
        from_nm = run_ok(axis_nm, values)
        from_um = run_ok(axis_nm / 1000.0, values, unit="um")
        # cm^-1 arrives in ascending wavenumber = descending wavelength: reverse the samples.
        wavenumber = (NM_PER_CM / axis_nm)[::-1]
        from_cm1 = run_ok(wavenumber, values[::-1], unit="cm-1")
        for other in (from_um, from_cm1):
            # Rounding of 1000x and 1e7/x round trips is a few ulp: 1e-12 relative is generous.
            assert other.grid.wavelength_nm == pytest.approx(
                from_nm.grid.wavelength_nm, rel=1e-12, abs=0
            )
            # Reflectance is a point sample: the values are only reordered, so bit-identical.
            np.testing.assert_array_equal(other.values, from_nm.values)
            assert other.method == from_nm.method
            assert other.gaps_filled_nm == from_nm.gaps_filled_nm == ()

    def test_cm1_values_carry_no_jacobian(self) -> None:
        """WP-1.3 AC4: values from a cm^-1 axis are not scaled by lambda^2 / 1e7."""
        axis_nm, values = smooth_case(5.0)
        wavenumber = (NM_PER_CM / axis_nm)[::-1]
        result = run_ok(wavenumber, values[::-1], unit="cm-1")
        expected = rho(result.grid.wavelength_nm)
        assert result.values == pytest.approx(expected, rel=0, abs=FLOAT32_ABS)

    def test_descending_nm_axis_is_reversed_with_its_values(self) -> None:
        """WP-1.3 AC4: a descending axis is sorted ascending and values follow their wavelength."""
        axis_nm, values = smooth_case(5.0)
        result = run_ok(axis_nm[::-1], values[::-1])
        assert np.all(np.diff(result.grid.wavelength_nm) > 0)
        assert result.values == pytest.approx(
            rho(result.grid.wavelength_nm), rel=0, abs=FLOAT32_ABS
        )

    def test_axis_to_nm_returns_ascending_float64(self) -> None:
        """WP-1.3 AC4: axis_to_nm output is ascending nm, float64, values paired to wavelengths."""
        axis, data = axis_to_nm(
            np.array([0.8, 0.6, 0.4]), np.array([0.3, 0.2, 0.1], dtype=np.float32), "um",
            "reflectance",
        )  # fmt: skip
        assert axis == pytest.approx([400.0, 600.0, 800.0], rel=1e-12, abs=0)
        assert data.dtype == np.float64
        np.testing.assert_array_equal(data, np.array([0.1, 0.2, 0.3], dtype=np.float32))

    def test_unsorted_axis_is_refused(self) -> None:
        """WP-1.3 AC4: an axis that is neither ascending nor descending raises UnusableAxisError."""
        with pytest.raises(UnusableAxisError, match="monotonic"):
            axis_to_nm(
                np.array([400.0, 500.0, 450.0, 600.0]), np.full(4, 0.5, np.float32), "nm",
                "reflectance",
            )  # fmt: skip

    def test_duplicate_wavelengths_are_refused(self) -> None:
        """WP-1.3 AC4: duplicate wavelengths raise UnusableAxisError."""
        with pytest.raises(UnusableAxisError, match="monotonic"):
            axis_to_nm(
                np.array([400.0, 500.0, 500.0, 600.0]), np.full(4, 0.5, np.float32), "nm",
                "reflectance",
            )  # fmt: skip

    @pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
    @pytest.mark.parametrize("unit", ["nm", "um", "cm-1"])
    def test_non_finite_wavelength_is_refused(self, unit: str, bad: float) -> None:
        """WP-1.3 AC4: a NaN or infinite wavelength raises InvalidPhysicalInputError."""
        axis = np.array([1.0, 2.0, bad, 4.0]) if unit != "cm-1" else np.array([1e3, 2e3, bad, 4e3])
        # NaN makes diff comparisons False, so the axis may fail either check first; both are
        # axis faults, but only the physical-input class is documented for non-finite values.
        with pytest.raises((InvalidPhysicalInputError, UnusableAxisError)):
            axis_to_nm(axis, np.full(4, 0.5, np.float32), unit, "reflectance")

    @pytest.mark.parametrize("unit", ["nm", "um", "cm-1"])
    @pytest.mark.parametrize("bad", [0.0, -5.0])
    def test_non_positive_wavelength_is_refused(self, unit: str, bad: float) -> None:
        """WP-1.3 AC4: a zero or negative wavelength raises InvalidPhysicalInputError."""
        axis = np.array([bad, 1.0, 2.0, 3.0])
        with pytest.raises(InvalidPhysicalInputError):
            axis_to_nm(axis, np.full(4, 0.5, np.float32), unit, "reflectance")

    def test_single_point_is_refused(self) -> None:
        """WP-1.3 AC4: a one-sample spectrum raises UnusableAxisError."""
        with pytest.raises(UnusableAxisError, match="at least 2"):
            axis_to_nm(np.array([500.0]), np.array([0.5], np.float32), "nm", "reflectance")

    def test_length_mismatch_is_refused(self) -> None:
        """WP-1.3 AC4: wavelengths and values of different length raise UnusableAxisError."""
        with pytest.raises(UnusableAxisError):
            axis_to_nm(np.array([1.0, 2.0, 3.0]), np.array([0.5, 0.5], np.float32), "nm",
                       "reflectance")  # fmt: skip

    def test_unsupported_unit_and_density_quantity_are_refused(self) -> None:
        """WP-1.3 AC4: other units, and spectral densities (which need a Jacobian), are refused."""
        wl, vals = np.array([400.0, 500.0]), np.array([0.5, 0.5], np.float32)
        with pytest.raises(ValueError, match="unit"):
            axis_to_nm(wl, vals, "THz", "reflectance")
        with pytest.raises(ValueError, match="density"):
            axis_to_nm(wl, vals, "nm", "radiance")
        for quantity in ("transmittance", "emissivity"):
            axis_to_nm(wl, vals, "nm", quantity)  # point samples are accepted


# ------------------------------------------------------------------------------------ AC5


def linear_fill(axis: NDArray, values: NDArray, left: int, right: int, index: int) -> float:
    """Straight line between two neighbours, written out by hand (no library call)."""
    t = (axis[index] - axis[left]) / (axis[right] - axis[left])
    return float((1.0 - t) * values[left] + t * values[right])


class TestGaps:
    """WP-1.3 AC5. Source step 5 nm from 380 to 820; index i is 380 + 5 i nm."""

    @staticmethod
    def with_gap(first: int, last: int) -> tuple[NDArray, NDArray, NDArray]:
        axis, values = smooth_case(5.0)
        stored = values.astype(np.float32).astype(np.float64)
        gapped = values.copy()
        gapped[first : last + 1] = np.nan
        return axis, stored, gapped

    def test_gap_narrower_than_limit_is_filled_and_recorded(self) -> None:
        """WP-1.3 AC5: a 2-sample gap (bracket 15 nm < 20) is filled on the straight line."""
        # NaN at 500 and 505 nm (indices 24, 25); neighbours at 495 (23) and 510 (26) nm.
        axis, stored, gapped = self.with_gap(24, 25)
        result = run_ok(axis, gapped)
        assert result.gaps_filled_nm == ((495.0, 510.0),)  # position and width (15 nm)
        assert result.gaps_kept_nm == ()
        by_wavelength = dict(zip(result.grid.wavelength_nm.tolist(), result.values.tolist(),
                                 strict=True))  # fmt: skip
        for index in (24, 25):
            assert by_wavelength[axis[index]] == pytest.approx(
                linear_fill(axis, stored, 23, 26, index), rel=1e-12, abs=0
            )
        assert not np.isnan(result.values).any()

    def test_gap_exactly_at_limit_is_filled(self) -> None:
        """WP-1.3 AC5: a gap whose bracket is exactly max_gap_nm (20 nm) is filled."""
        axis, stored, gapped = self.with_gap(24, 26)  # bracket 495 to 515 nm = 20 nm
        result = run_ok(axis, gapped, options=ProcessingOptions(max_gap_nm=20.0))
        assert result.gaps_filled_nm == ((495.0, 515.0),)
        by_wavelength = dict(zip(result.grid.wavelength_nm.tolist(), result.values.tolist(),
                                 strict=True))  # fmt: skip
        for index in (24, 25, 26):
            assert by_wavelength[axis[index]] == pytest.approx(
                linear_fill(axis, stored, 23, 27, index), rel=1e-12, abs=0
            )

    def test_gap_one_sample_wider_than_limit_is_rejected_by_default(self) -> None:
        """WP-1.3 AC5: a gap one sample wider than the limit is rejected, naming the gap."""
        _, _, gapped = self.with_gap(24, 27)  # bracket 495 to 520 nm = 25 nm
        axis = source_axis(5.0)
        rejected = run_rejected(axis, gapped, options=ProcessingOptions(max_gap_nm=20.0))
        assert rejected.reason is ReasonCode.GAP_TOO_WIDE
        assert "495" in rejected.detail
        assert "520" in rejected.detail
        assert "max_gap_nm=20" in rejected.detail

    def test_wide_gap_is_kept_as_nan_when_allowed(self) -> None:
        """WP-1.3 AC5: with keep_wide_gaps the NaNs stay, exactly in the gap, and are recorded."""
        axis, stored, gapped = self.with_gap(24, 27)
        options = ProcessingOptions(max_gap_nm=20.0, keep_wide_gaps=True)
        result = run_ok(axis, gapped, options=options)
        assert result.gaps_kept_nm == ((495.0, 520.0),)
        assert result.gaps_filled_nm == ()
        wavelength = result.grid.wavelength_nm
        in_gap = (wavelength > 495.0) & (wavelength < 520.0)
        assert in_gap.sum() == 4
        assert np.isnan(result.values[in_gap]).all()
        # Everything else is untouched and exactly the stored value.
        mask = np.isin(axis, wavelength[~in_gap])
        np.testing.assert_array_equal(result.values[~in_gap], stored[mask])

    def test_gap_at_the_start_has_no_left_neighbour_and_is_not_extrapolated(self) -> None:
        """WP-1.3 AC5: NaN at the first samples of a spectrum starting at the grid start."""
        axis = source_axis(5.0, 400.0, 800.0)
        values = rho(axis)
        values[0:3] = np.nan  # 400, 405, 410 nm; nothing measured at or below 400 nm
        rejected = run_rejected(axis, values)
        assert rejected.reason is ReasonCode.INSUFFICIENT_COVERAGE
        assert "never extrapolates" in rejected.detail

    def test_gap_at_the_end_has_no_right_neighbour_and_is_not_extrapolated(self) -> None:
        """WP-1.3 AC5: NaN at the last samples of a spectrum ending at the grid end is rejected."""
        axis = source_axis(5.0, 400.0, 800.0)
        values = rho(axis)
        values[-3:] = np.nan  # 790, 795, 800 nm; nothing measured at or above 800 nm
        rejected = run_rejected(axis, values)
        assert rejected.reason is ReasonCode.INSUFFICIENT_COVERAGE

    def test_gap_reaching_the_grid_edge_from_outside_is_interior(self) -> None:
        """WP-1.3 AC5: NaN at 400-410 nm is filled when 395 nm is measured (a left neighbour)."""
        axis = source_axis(5.0)
        values = rho(axis)
        stored = values.astype(np.float32).astype(np.float64)
        values[4:7] = np.nan  # 400, 405, 410 nm; bracket 395 to 415 nm = 20 nm
        result = run_ok(axis, values)
        assert result.gaps_filled_nm == ((395.0, 415.0),)
        assert result.values[1] == pytest.approx(
            linear_fill(axis, stored, 3, 7, 4), rel=1e-12, abs=0
        )  # result.grid starts at 395 nm: index 1 is 400 nm

    def test_leading_nan_outside_the_grid_is_ignored(self) -> None:
        """WP-1.3 AC5: NaN before the grid start, with a measured sample at the start, is no gap."""
        axis = source_axis(5.0)
        values = rho(axis)
        values[:4] = np.nan  # 380 to 395 nm; 400 nm is measured
        result = run_ok(axis, values)
        assert result.gaps_filled_nm == ()
        assert result.gaps_kept_nm == ()
        assert result.grid.start_nm == 400.0
        assert not np.isnan(result.values).any()

    def test_two_gaps_each_recorded_in_order(self) -> None:
        """WP-1.3 AC5: two narrow gaps are both filled by their own neighbours and recorded."""
        axis, stored, gapped = self.with_gap(24, 24)
        gapped[40:42] = np.nan  # 580 and 585 nm
        result = run_ok(axis, gapped)
        assert result.gaps_filled_nm == ((495.0, 505.0), (575.0, 590.0))
        by_wavelength = dict(zip(result.grid.wavelength_nm.tolist(), result.values.tolist(),
                                 strict=True))  # fmt: skip
        assert by_wavelength[axis[24]] == pytest.approx(
            linear_fill(axis, stored, 23, 25, 24), rel=1e-12, abs=0
        )
        for index in (40, 41):
            assert by_wavelength[axis[index]] == pytest.approx(
                linear_fill(axis, stored, 39, 42, index), rel=1e-12, abs=0
            )

    def test_one_narrow_and_one_wide_gap(self) -> None:
        """WP-1.3 AC5: with keep_wide_gaps, the narrow gap is filled and the wide one kept."""
        axis, _stored, gapped = self.with_gap(24, 24)
        gapped[50:56] = np.nan  # 630 to 655 nm, bracket 625 to 660 = 35 nm
        options = ProcessingOptions(max_gap_nm=20.0, keep_wide_gaps=True)
        result = run_ok(axis, gapped, options=options)
        assert result.gaps_filled_nm == ((495.0, 505.0),)
        assert result.gaps_kept_nm == ((625.0, 660.0),)
        assert np.isnan(result.values).sum() == 6

    def test_all_nan_spectrum_is_rejected(self) -> None:
        """WP-1.3 AC5: an all-NaN spectrum is rejected with a reason, not filled with anything."""
        axis = source_axis(5.0)
        rejected = run_rejected(axis, np.full(axis.size, np.nan))
        assert rejected.reason is ReasonCode.INSUFFICIENT_COVERAGE
        assert "NaN" in rejected.detail

    def test_gap_width_is_recorded_in_nm_for_a_um_axis(self) -> None:
        """WP-1.3 AC5: gap positions are recorded in nm even when the source axis is um."""
        axis, _, gapped = self.with_gap(24, 25)
        result = run_ok(axis / 1000.0, gapped, unit="um")
        assert len(result.gaps_filled_nm) == 1
        assert result.gaps_filled_nm[0] == pytest.approx((495.0, 510.0), rel=1e-12, abs=0)

    def test_gap_filled_before_any_nm_limit_uses_wavelength_not_index(self) -> None:
        """WP-1.3 AC5: filling is linear in wavelength on a non-uniform axis, not in index."""
        axis = np.array([380.0, 400.0, 410.0, 500.0, 520.0, 800.0, 820.0])
        values = rho(axis)
        stored = values.astype(np.float32).astype(np.float64)
        values[3] = np.nan  # between 410 and 520 nm: bracket 110 nm, so widen the limit
        result = run_ok(axis, values, options=ProcessingOptions(max_gap_nm=110.0))
        assert result.gaps_filled_nm == ((410.0, 520.0),)
        by_wavelength = dict(zip(result.grid.wavelength_nm.tolist(), result.values.tolist(),
                                 strict=True))  # fmt: skip
        assert by_wavelength[500.0] == pytest.approx(
            linear_fill(axis, stored, 2, 4, 3), rel=1e-12, abs=0
        )
        # Index-linear would give the midpoint of the neighbours; the lambda-linear value
        # differs from it by about (500-465)/110 of the step, well above rounding.
        midpoint = 0.5 * (stored[2] + stored[4])
        assert abs(by_wavelength[500.0] - midpoint) > 1e-3


# ------------------------------------------------------------------------------------ AC6


def flat_case(level: float = 0.5, step_nm: float = 5.0) -> tuple[NDArray, NDArray]:
    axis = source_axis(step_nm)
    return axis, np.full(axis.size, level)


class TestRange:
    """WP-1.3 AC6."""

    def test_small_excursions_are_clipped_to_exactly_0_and_1_and_recorded(self) -> None:
        """WP-1.3 AC6: values just below 0 and above 1 within tolerance become exactly 0 and 1."""
        axis, values = flat_case(0.5)
        values[10] = -0.015  # 430 nm: 0.015 below 0
        values[30] = 1.01  # 530 nm: 0.01 above 1
        values[31] = 1.005
        result = run_ok(axis, values)  # default tolerance 0.02
        by_wavelength = dict(zip(result.grid.wavelength_nm.tolist(), result.values.tolist(),
                                 strict=True))  # fmt: skip
        assert by_wavelength[430.0] == 0.0
        assert by_wavelength[530.0] == 1.0
        assert by_wavelength[535.0] == 1.0
        assert result.clipped_samples == 3
        # The largest excursion is 0.015 (below 0); float32 storage of -0.015 is within 1e-9.
        assert result.clip_max_excursion == pytest.approx(0.015, rel=0, abs=1e-9)
        assert result.values.min() >= 0.0
        assert result.values.max() <= 1.0

    def test_excursion_exactly_at_the_tolerance_is_clipped(self) -> None:
        """WP-1.3 AC6: an excursion equal to the tolerance is clipped, on both sides."""
        # 0.25 and 1.25 are exact in binary, so the excursion is exactly the tolerance.
        axis, values = flat_case(0.5)
        values[10] = -0.25
        values[30] = 1.25
        result = run_ok(axis, values, options=ProcessingOptions(clip_tolerance=0.25))
        assert result.clipped_samples == 2
        assert result.clip_max_excursion == 0.25

    def test_decimal_tolerance_is_honoured_for_a_value_written_with_it(self) -> None:
        """WP-1.3 AC6: 1.02 with clip_tolerance 0.02 is accepted (1.02 - 1 > 0.02 in binary)."""
        axis, values = flat_case(0.5)
        values[30] = 1.02
        options = ProcessingOptions(clip_tolerance=0.02)
        result = prepare(
            axis, values, grid=GRID, coverage_nm=(400.0, 800.0), options=options,
            grid_min_step_nm=10.0,
        )  # fmt: skip
        assert isinstance(result, Prepared)
        assert result.clipped_samples == 1

    @pytest.mark.parametrize(("value", "side"), [(1.2500001, "above"), (-0.2500001, "below")])
    def test_just_beyond_the_tolerance_is_rejected(self, value: float, side: str) -> None:
        """WP-1.3 AC6: an excursion 1.2e-7 beyond the tolerance excludes the spectrum."""
        # The step beyond the tolerance (1.2e-7) is the float32 spacing near 1.25: representable.
        axis, values = flat_case(0.5)
        values[30] = value
        rejected = run_rejected(axis, values, options=ProcessingOptions(clip_tolerance=0.25))
        assert rejected.reason is ReasonCode.OUT_OF_RANGE, side
        assert "clip tolerance" in rejected.detail

    def test_values_beyond_tolerance_are_not_clipped_into_range(self) -> None:
        """WP-1.3 AC6: a value 0.3 above 1 (tolerance 0.02) excludes the spectrum, never clips."""
        axis, values = flat_case(0.5)
        values[30] = 1.3
        rejected = run_rejected(axis, values)
        assert rejected.reason is ReasonCode.OUT_OF_RANGE
        assert "1.3" in rejected.detail

    def test_percent_scaled_spectrum_is_refused_naming_percent(self) -> None:
        """WP-1.3 AC6: values 0 to 100 are refused as SCALE_SUSPECT, naming percent scaling."""
        axis = source_axis(5.0)
        values = 100.0 * rho(axis)  # 25 to 86: median far above 1
        rejected = run_rejected(axis, values)
        assert rejected.reason is ReasonCode.SCALE_SUSPECT
        assert "percent" in rejected.detail
        assert "divide" in rejected.detail  # tells the producer the remedy

    def test_scaled_integers_are_refused_naming_the_scale(self) -> None:
        """WP-1.3 AC6: values on a 0-10000 scale are refused naming scaled integers."""
        axis = source_axis(5.0)
        rejected = run_rejected(axis, 10000.0 * rho(axis))
        assert rejected.reason is ReasonCode.SCALE_SUSPECT
        assert "scaled integers" in rejected.detail

    def test_scale_check_comes_before_the_range_check(self) -> None:
        """WP-1.3 AC6: percent data is reported as percent, not as a generic range failure."""
        axis, values = flat_case(50.0)
        assert run_rejected(axis, values).reason is ReasonCode.SCALE_SUSPECT

    def test_dark_percent_spectrum_below_median_limit_is_still_out_of_range(self) -> None:
        """WP-1.3 AC6: percent data with median 1.0 (a 1 % surface) fails the range check."""
        axis, values = flat_case(1.0)
        values[30] = 6.0
        assert run_rejected(axis, values).reason is ReasonCode.OUT_OF_RANGE

    @pytest.mark.parametrize("level", [0.0, 1.0])
    def test_constant_zero_and_one_pass_unchanged(self, level: float) -> None:
        """WP-1.3 AC6: all-0 and all-1 spectra pass with nothing clipped and values untouched."""
        axis, values = flat_case(level)
        result = run_ok(axis, values)
        assert result.clipped_samples == 0
        assert result.clip_max_excursion == 0.0
        assert np.all(result.values == level)
        assert result.gaps_filled_nm == ()

    @pytest.mark.parametrize("sentinel", [-1.23e34, 1.23e34, -9999.0])
    def test_fill_sentinels_are_rejected_not_clipped(self, sentinel: float) -> None:
        """WP-1.3 AC6: a sentinel such as -1.23e34 excludes the spectrum, never becomes 0."""
        axis, values = smooth_case(5.0)
        values[30] = sentinel
        rejected = run_rejected(axis, values)
        assert rejected.reason is ReasonCode.OUT_OF_RANGE

    def test_all_sentinel_spectrum_is_rejected(self) -> None:
        """WP-1.3 AC6: a spectrum made only of -1.23e34 is rejected (median is far below 0)."""
        axis, values = flat_case(-1.23e34)
        assert run_rejected(axis, values).reason is ReasonCode.OUT_OF_RANGE

    def test_only_the_working_window_is_checked(self) -> None:
        """WP-1.3 AC6 (module rule): values outside the grid span do not decide the outcome."""
        axis, values = smooth_case(5.0)
        values[0] = 5.0  # 380 nm, below the 400 nm grid start; window starts at 400 nm
        result = run_ok(axis, values)
        assert result.clipped_samples == 0

    def test_clip_applies_before_gap_filling(self) -> None:
        """WP-1.3 order: a clipped neighbour (1.01 -> 1) is what a gap is filled from."""
        axis, values = flat_case(0.5)
        values[23] = 1.01  # 495 nm
        values[24:26] = np.nan  # 500, 505 nm; right neighbour 510 nm is 0.5
        result = run_ok(axis, values)
        by_wavelength = dict(zip(result.grid.wavelength_nm.tolist(), result.values.tolist(),
                                 strict=True))  # fmt: skip
        # Straight line from (495, 1.0) to (510, 0.5): at 500 nm 1 - 5/15 * 0.5.
        assert by_wavelength[500.0] == pytest.approx(1.0 - (5.0 / 15.0) * 0.5, rel=1e-12, abs=0)
        assert by_wavelength[505.0] == pytest.approx(1.0 - (10.0 / 15.0) * 0.5, rel=1e-12, abs=0)


# ------------------------------------------------------------------------------------ AC7


class TestResampling:
    """WP-1.3 AC7. The rule: rebin iff grid_min_step / window_max_source_step >= ratio (3)."""

    @pytest.mark.parametrize("step_nm", [10.0, 20.0])
    def test_source_no_finer_than_grid_uses_interpolate_within_the_error_bound(
        self, step_nm: float
    ) -> None:
        """WP-1.3 AC7a: same or coarser source: interpolate, within h^2 max|f''| / 8 of rho."""
        axis, values = smooth_case(step_nm)
        prepared = run_ok(axis, values)
        assert prepared.method == INTERPOLATE
        result = resample(prepared)
        assert result.shape == (GRID.size,)
        # Linear interpolation error bound h^2 max|rho''| / 8 for source spacing h, plus
        # float32 storage rounding of the values.
        bound = step_nm**2 * RHO_D2_MAX / 8.0 + FLOAT32_ABS
        assert np.max(np.abs(result - rho(GRID.wavelength_nm))) <= bound

    def test_source_much_finer_uses_rebin_equal_to_the_bin_average(self) -> None:
        """WP-1.3 AC7b: a 0.5 nm source on a 10 nm grid equals the quad bin average of rho."""
        axis, values = smooth_case(0.5)
        prepared = run_ok(axis, values)
        assert prepared.method == REBIN
        result = resample(prepared)
        edges = GRID.bin_edges_nm
        oracle = np.array(
            [
                quad(lambda x: float(rho(x)), edges[j], edges[j + 1])[0] / (edges[j + 1] - edges[j])
                for j in range(GRID.size)
            ]
        )
        # Every x in a target bin lies within h/2 of the sample whose bin holds it, so the
        # histogram mean differs from the true mean by at most max|rho'| h / 2 (+ float32).
        bound = RHO_D1_MAX * 0.5 / 2.0 + FLOAT32_ABS
        assert np.max(np.abs(result - oracle)) <= bound

    def test_narrow_line_proves_rebin_not_interpolate(self) -> None:
        """WP-1.3 AC7b: with an absorption line, the result is the bin mean, not the point value."""
        sigma_nm = 0.425  # FWHM 1 nm
        centre_nm = 760.3

        def line(x: float) -> float:
            return 0.9 * (1.0 - 0.8 * math.exp(-((x - centre_nm) ** 2) / (2.0 * sigma_nm**2)))

        axis = source_axis(0.1)
        values = np.array([line(x) for x in axis])
        prepared = run_ok(axis, values)
        assert prepared.method == REBIN
        result = resample(prepared)
        index = int(np.flatnonzero(GRID.wavelength_nm == 760.0)[0])
        mean = quad(line, 755.0, 765.0, points=[centre_nm])[0] / 10.0
        point_value = line(760.0)
        # What interpolate would give (sample at 760.0 exists on the 0.1 nm axis), by hand.
        interpolated = float(np.interp(760.0, axis, values.astype(np.float32).astype(np.float64)))
        assert abs(interpolated - mean) > 0.4  # the two methods differ visibly
        assert interpolated == pytest.approx(point_value, rel=0, abs=1e-6)
        # Midpoint rule over a bin of width h: error <= h^2 max|f''| / 24 with
        # max|f''| = 0.9 * 0.8 / sigma^2 = 3.99 per nm^2, h = 0.1 nm: 1.7e-3.
        assert result[index] == pytest.approx(mean, rel=0, abs=2.0e-3)
        assert abs(result[index] - interpolated) > 0.4

    @pytest.mark.parametrize(
        ("step_nm", "method"), [(3.0, REBIN), (3.4, INTERPOLATE), (10.0, INTERPOLATE), (1.0, REBIN)]
    )
    def test_switch_point_either_side_of_the_default_threshold(
        self, step_nm: float, method: str
    ) -> None:
        """WP-1.3 AC7c: grid step 10 nm, threshold 3: 3.0 nm source rebins, 3.4 nm interpolates."""
        # 10 / 3.0 = 3.33 >= 3 and 10 / 3.4 = 2.94 < 3: neither is near enough to the boundary
        # for rounding to matter.
        axis = source_axis(step_nm, 380.0, 820.0)
        values = np.full(axis.size, 0.5)
        result = run_ok(axis, values)
        assert result.method == method
        assert result.step_ratio == pytest.approx(10.0 / step_nm, rel=1e-9, abs=0)

    def test_threshold_is_inclusive_and_configurable(self) -> None:
        """WP-1.3 AC7c: ratio exactly at the threshold rebins; just above the ratio interpolates."""
        # Step 2.5 nm is exact in binary: ratio is exactly 10 / 2.5 = 4.
        axis = source_axis(2.5)
        values = np.full(axis.size, 0.5)
        at = run_ok(axis, values, options=ProcessingOptions(rebin_min_step_ratio=4.0))
        above = run_ok(axis, values, options=ProcessingOptions(rebin_min_step_ratio=4.5))
        assert at.step_ratio == 4.0
        assert at.method == REBIN
        assert above.method == INTERPOLATE

    def test_largest_source_step_in_the_window_decides(self) -> None:
        """WP-1.3 AC7c: one 12 nm hole in a 2 nm axis makes the source too coarse to rebin."""
        axis = np.concatenate([source_axis(2.0, 380.0, 600.0), source_axis(2.0, 612.0, 820.0)])
        result = run_ok(axis, np.full(axis.size, 0.5))
        assert result.step_ratio == pytest.approx(10.0 / 12.0, rel=1e-12, abs=0)
        assert result.method == INTERPOLATE

    def test_coarse_steps_outside_the_window_are_ignored(self) -> None:
        """WP-1.3 AC7c: a 40 nm step beyond the grid span does not stop a fine source rebinning."""
        axis = np.concatenate([[300.0, 340.0], source_axis(2.0, 380.0, 820.0), [860.0, 900.0]])
        result = run_ok(axis, np.full(axis.size, 0.5))
        assert result.method == REBIN
        assert result.step_ratio == 5.0

    @pytest.mark.parametrize(
        ("start_nm", "stop_nm"), [(405.0, 820.0), (380.0, 795.0), (405.0, 795.0)]
    )
    def test_source_one_sample_short_of_the_grid_is_excluded(
        self, start_nm: float, stop_nm: float
    ) -> None:
        """WP-1.3 AC7d: a source stopping one 5 nm sample short at either end is excluded."""
        axis = source_axis(5.0, start_nm, stop_nm)
        rejected = run_rejected(axis, np.full(axis.size, 0.5))
        assert rejected.reason is ReasonCode.INSUFFICIENT_COVERAGE
        assert "never extrapolates" in rejected.detail

    def test_source_exactly_covering_the_grid_is_accepted_without_extrapolation(self) -> None:
        """WP-1.3 AC7d: a source from exactly 400 to 800 nm is accepted, resamples with no NaN."""
        axis, values = smooth_case(5.0)
        axis, values = axis[4:-4], values[4:-4]
        assert axis[0] == 400.0
        assert axis[-1] == 800.0
        prepared = run_ok(axis, values)
        assert prepared.grid.start_nm == 400.0
        assert prepared.grid.stop_nm == 800.0
        assert not np.isnan(resample(prepared)).any()

    def test_window_stops_at_the_grid_ends(self) -> None:
        """WP-1.3 AC7d: samples beyond the grid ends are trimmed to the last one at or past each."""
        axis, values = smooth_case(5.0)
        prepared = run_ok(axis, values)
        assert prepared.grid.start_nm == 400.0
        assert prepared.grid.stop_nm == 800.0
        assert prepared.source_min_nm == 380.0
        assert prepared.source_max_nm == 820.0

    def test_unit_rounding_at_the_grid_end_does_not_lose_the_spectrum(self) -> None:
        """WP-1.3 AC7d: 1e7 / (1e7 / 1900) gives 1899.9999999999998 nm, still covering 1900."""
        grid = SpectralGrid.regular(1800.0, 1900.0, 10.0)
        wavelength_nm = np.arange(1790.0, 1901.0, 10.0)  # ends exactly at the grid end
        wavenumber = (NM_PER_CM / wavelength_nm)[::-1]
        converted, _ = axis_to_nm(
            wavenumber, np.full(wavenumber.size, 0.5, np.float32), "cm-1", "reflectance"
        )
        assert converted[-1] < 1900.0  # the case is not trivial: rounding really moved it
        result = run_ok(wavenumber, np.full(wavenumber.size, 0.5), unit="cm-1", grid=grid)
        assert result.grid.stop_nm == 1900.0  # snapped onto the grid end
        assert not np.isnan(resample(result, grid)).any()

    def test_um_source_with_no_overlap_is_excluded_cleanly(self) -> None:
        """WP-1.3 AC7e: a 2.6 to 3.0 um source against a 400 to 800 nm grid is excluded cleanly."""
        axis_um = np.linspace(2.6, 3.0, 81)
        rejected = run_rejected(axis_um, np.full(axis_um.size, 0.5), unit="um")
        assert rejected.reason is ReasonCode.INSUFFICIENT_COVERAGE

    def test_axis_labelled_nm_but_written_in_um_is_excluded_cleanly(self) -> None:
        """WP-1.3 AC7e: 0.4 to 0.8 labelled nm (a units mistake) is excluded, no exception."""
        axis = np.linspace(0.4, 0.8, 81)
        rejected = run_rejected(axis, np.full(axis.size, 0.5), unit="nm")
        assert rejected.reason is ReasonCode.INSUFFICIENT_COVERAGE

    def test_cm1_source_with_no_overlap_is_excluded_cleanly(self) -> None:
        """WP-1.3 AC7e: 4000 to 5000 cm^-1 (2000 to 2500 nm) against a 400 to 800 nm grid."""
        wavenumber = np.linspace(4000.0, 5000.0, 101)
        rejected = run_rejected(wavenumber, np.full(wavenumber.size, 0.5), unit="cm-1")
        assert rejected.reason is ReasonCode.INSUFFICIENT_COVERAGE

    def test_wider_coverage_requirement_is_enforced(self) -> None:
        """WP-1.3 AC7d: coverage_nm wider than the grid excludes a source covering only the grid."""
        axis, values = smooth_case(5.0)
        axis, values = axis[4:-4], values[4:-4]  # exactly 400 to 800 nm
        rejected = run_rejected(axis, values, coverage_nm=(390.0, 810.0))
        assert rejected.reason is ReasonCode.INSUFFICIENT_COVERAGE


# ------------------------------------------------------------------------------ order of operations


class TestOrderAndRecord:
    """The order the module applies: axis, coverage, window, scale, range, gaps, method."""

    def test_clean_spectrum_records_nothing_done(self) -> None:
        """WP-1.3: a spectrum needing no repair lists no gaps and no clipping."""
        axis, values = smooth_case(5.0)
        result = run_ok(axis, values)
        assert result.gaps_filled_nm == ()
        assert result.gaps_kept_nm == ()
        assert result.clipped_samples == 0
        assert result.clip_max_excursion == 0.0

    def test_record_lists_every_step_with_magnitudes(self) -> None:
        """WP-1.3: clipping and gap filling together are both recorded, with counts and widths."""
        axis, values = smooth_case(5.0)
        values[10] = 1.015  # 430 nm
        values[11] = -0.005  # 435 nm
        values[60:63] = np.nan  # 680, 685, 690 nm; bracket 675 to 695 nm
        result = run_ok(axis, values)
        assert result.clipped_samples == 2
        assert result.clip_max_excursion == pytest.approx(0.015, rel=0, abs=1e-6)
        assert result.gaps_filled_nm == ((675.0, 695.0),)

    def test_coverage_is_checked_before_scale(self) -> None:
        """WP-1.3 order: a percent-scaled spectrum that also lacks coverage reports coverage."""
        axis = source_axis(5.0, 405.0, 820.0)
        rejected = run_rejected(axis, np.full(axis.size, 50.0))
        assert rejected.reason is ReasonCode.INSUFFICIENT_COVERAGE

    def test_range_is_checked_before_gaps(self) -> None:
        """WP-1.3 order: an out-of-range spectrum with a wide gap reports OUT_OF_RANGE."""
        axis, values = smooth_case(5.0)
        values[24:30] = np.nan
        values[50] = 1.5
        assert run_rejected(axis, values).reason is ReasonCode.OUT_OF_RANGE

    def test_missing_values_are_ignored_by_the_range_and_scale_checks(self) -> None:
        """WP-1.3 order: NaN gaps do not disturb the scale median or the range extrema."""
        axis, values = smooth_case(5.0)
        values[24:26] = np.nan
        result = run_ok(axis, values)
        assert result.clipped_samples == 0

    def test_conversion_precedes_gap_limit(self) -> None:
        """WP-1.3 order: a 15 nm gap on a um axis is compared with max_gap_nm in nm, not um."""
        axis, values = smooth_case(5.0)
        values[24:26] = np.nan
        tight = ProcessingOptions(max_gap_nm=14.0)
        assert (
            run_rejected(axis / 1000.0, values, unit="um", options=tight).reason
            is ReasonCode.GAP_TOO_WIDE
        )
        assert isinstance(run(axis / 1000.0, values, unit="um"), Prepared)


# ------------------------------------------------------------------------------ properties


@st.composite
def spectra(draw: st.DrawFn) -> tuple[NDArray, NDArray, ProcessingOptions]:
    """A smooth spectrum with a few NaN runs and out-of-range spikes, plus random options."""
    step = draw(st.sampled_from([1.0, 2.5, 5.0, 10.0, 20.0]))
    start = draw(st.sampled_from([380.0, 395.0, 400.0, 405.0]))
    stop = draw(st.sampled_from([795.0, 800.0, 805.0, 820.0]))
    axis = np.arange(start, stop + 0.5 * step, step)
    n = axis.size
    values = rho(axis) * draw(st.sampled_from([1.0, 1.0, 1.0, 100.0]))
    for _ in range(draw(st.integers(0, 3))):  # NaN runs
        first = draw(st.integers(0, n - 1))
        values[first : first + draw(st.integers(1, 12))] = np.nan
    for _ in range(draw(st.integers(0, 2))):  # spikes outside [0, 1]
        values[draw(st.integers(0, n - 1))] = draw(
            st.sampled_from([-0.1, -0.03, -0.015, 1.01, 1.03, 1.2, 5.0, -1.23e34])
        )
    options = ProcessingOptions(
        max_gap_nm=draw(st.sampled_from([0.0, 5.0, 20.0, 60.0])),
        keep_wide_gaps=draw(st.booleans()),
        clip_tolerance=draw(st.sampled_from([0.0, 0.02, 0.05])),
    )
    return axis, values, options


@HYPOTHESIS
@given(spectra())
def test_accepted_spectra_satisfy_the_output_contract(
    case: tuple[NDArray, NDArray, ProcessingOptions],
) -> None:
    """WP-1.3 AC5-7 property: accepted output is in [0, 1], on the grid, NaN only if allowed."""
    axis, values, options = case
    result = run(axis, values, options=options)
    if isinstance(result, Rejected):
        assert isinstance(result.reason, ReasonCode)
        assert result.detail.strip()
        return
    assert result.grid.start_nm <= GRID.start_nm
    assert result.grid.stop_nm >= GRID.stop_nm
    finite = result.values[~np.isnan(result.values)]
    assert finite.min() >= 0.0
    assert finite.max() <= 1.0
    resampled = resample(result)
    assert resampled.shape == (GRID.size,)
    if not options.keep_wide_gaps:
        assert not np.isnan(result.values).any()
        assert not np.isnan(resampled).any()
        assert result.gaps_kept_nm == ()
    else:
        assert np.isnan(result.values).any() == bool(result.gaps_kept_nm)
        # NaN may only reach the output through a recorded kept gap.
        if np.isnan(resampled).any():
            assert result.gaps_kept_nm
    for left, right in result.gaps_filled_nm:
        assert 0.0 < right - left <= options.max_gap_nm * (1.0 + 1e-9)
    for left, right in result.gaps_kept_nm:
        assert right - left > options.max_gap_nm


@HYPOTHESIS
@given(spectra())
def test_preparing_twice_gives_identical_results(
    case: tuple[NDArray, NDArray, ProcessingOptions],
) -> None:
    """WP-1.3 property: preparation is deterministic: same input, bit-identical output."""
    axis, values, options = case
    first = run(axis, values, options=options)
    second = run(axis.copy(), values.copy(), options=options)
    assert type(first) is type(second)
    if isinstance(first, Prepared) and isinstance(second, Prepared):
        np.testing.assert_array_equal(first.values, second.values)
        np.testing.assert_array_equal(first.grid.wavelength_nm, second.grid.wavelength_nm)
        assert first.method == second.method
        assert first.gaps_filled_nm == second.gaps_filled_nm
        assert first.clipped_samples == second.clipped_samples
    else:
        assert first == second


@HYPOTHESIS
@given(spectra(), st.sampled_from(["nm", "um", "cm-1"]))
def test_unit_of_the_axis_does_not_change_the_outcome(
    case: tuple[NDArray, NDArray, ProcessingOptions], unit: str
) -> None:
    """WP-1.3 AC4 property: the same samples in nm, um or cm^-1 reach the same decision."""
    axis, values, options = case
    reference = run(axis, values, options=options)
    if unit == "um":
        other = run(axis / 1000.0, values, unit="um", options=options)
    elif unit == "cm-1":
        other = run((NM_PER_CM / axis)[::-1], values[::-1], unit="cm-1", options=options)
    else:
        other = reference
    assert type(other) is type(reference)
    if isinstance(reference, Rejected):
        assert isinstance(other, Rejected)
        # Equal up to the 1e-9 snapping of wavelengths at the grid ends: compare the reason.
        assert other.reason is reference.reason
    else:
        assert isinstance(other, Prepared)
        np.testing.assert_array_equal(other.values, reference.values)
        assert other.method == reference.method


class TestDefensivePaths:
    """prepare() called directly, bypassing axis_to_nm's checks."""

    @staticmethod
    def direct(axis: NDArray, grid: SpectralGrid = GRID) -> Prepared | Rejected:
        return prepare(
            axis,
            np.full(axis.size, 0.5),
            grid=grid,
            coverage_nm=(grid.start_nm, grid.stop_nm),
            options=ProcessingOptions(),
            grid_min_step_nm=10.0,
        )

    def test_duplicate_wavelength_in_the_window_is_rejected_not_raised(self) -> None:
        """WP-1.3 AC4: a duplicate that reaches prepare() gives AXIS_UNUSABLE, no exception."""
        axis = np.concatenate([source_axis(5.0), [500.0]])
        axis.sort()
        result = self.direct(axis)
        assert isinstance(result, Rejected)
        assert result.reason is ReasonCode.AXIS_UNUSABLE
