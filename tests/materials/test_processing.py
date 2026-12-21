"""Tests for orss.materials.processing (WP-1.3b, acceptance criteria 4 to 7; updated by WP-1.3e).

WP-1.3e changed the rules for gaps (limit 10 nm, curvature guard, no ``keep_wide_gaps``), range
(isolated out-of-range samples are marked missing, clipping moved to the pack grid) and coverage
(partly measured spectra are kept): the tests of those rules here were rewritten for the new
behaviour; the new rules themselves are tested in ``test_missing_data.py``.

Oracles are independent of the code under test: an analytic reflectance function, straight-line
interpolation written out by hand, ``scipy.integrate.quad`` for bin averages, and the
interpolation error bound h^2 max|f''| / 8.

Stored spectra are float32 (as in OpenSpecLib), so every helper here casts to float32 first;
oracles are then computed from those stored values or compared with a stated float32 allowance.
"""

from __future__ import annotations

import math
from dataclasses import replace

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
    assess_pack_row,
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
        coverage_nm=coverage_nm,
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
            assert other.filled_ranges_nm == from_nm.filled_ranges_nm == ()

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
    """WP-1.3 AC5 as changed by WP-1.3e (R2). Source step 5 nm from 380 to 820; index i is
    380 + 5 i nm; the default limit is 10 nm."""

    @staticmethod
    def with_gap(first: int, last: int) -> tuple[NDArray, NDArray, NDArray]:
        axis, values = smooth_case(5.0)
        stored = values.astype(np.float32).astype(np.float64)
        gapped = values.copy()
        gapped[first : last + 1] = np.nan
        return axis, stored, gapped

    def test_gap_narrower_than_limit_is_filled_and_recorded(self) -> None:
        """WP-1.3 AC5, R2: one missing 5 nm sample (bracket 10 nm, under 12 nm) is filled."""
        # NaN at 500 nm (index 24); neighbours at 495 (23) and 505 (25) nm.
        axis, stored, gapped = self.with_gap(24, 24)
        result = run_ok(axis, gapped, options=ProcessingOptions(max_gap_nm=12.0))
        assert result.filled_ranges_nm == ((495.0, 505.0),)  # position and width (10 nm)
        by_wavelength = dict(zip(result.grid.wavelength_nm.tolist(), result.values.tolist(),
                                 strict=True))  # fmt: skip
        assert by_wavelength[axis[24]] == pytest.approx(
            linear_fill(axis, stored, 23, 25, 24), rel=1e-12, abs=0
        )
        assert not np.isnan(result.values).any()

    def test_a_2_sample_gap_is_wider_than_the_default_limit_and_stays_missing(self) -> None:
        """WP-1.3 AC5, R2: the old default (20 nm) filled this; the new one (10 nm) does not."""
        axis, _, gapped = self.with_gap(24, 25)  # bracket 495 to 510 nm = 15 nm
        old_default = run_ok(axis, gapped, options=ProcessingOptions(max_gap_nm=20.0))
        assert old_default.filled_ranges_nm == ((495.0, 510.0),)
        result = run_ok(axis, gapped)
        assert result.filled_ranges_nm == ()
        assert np.isnan(result.values).sum() == 2
        assert result.missing_ranges == ((500.0, 505.0, "not_finite"),)

    def test_gap_exactly_at_limit_is_filled(self) -> None:
        """WP-1.3 AC5, R2: a gap whose bracket is exactly max_gap_nm (20 nm) is filled."""
        axis, stored, gapped = self.with_gap(24, 26)  # bracket 495 to 515 nm = 20 nm
        result = run_ok(axis, gapped, options=ProcessingOptions(max_gap_nm=20.0))
        assert result.filled_ranges_nm == ((495.0, 515.0),)
        by_wavelength = dict(zip(result.grid.wavelength_nm.tolist(), result.values.tolist(),
                                 strict=True))  # fmt: skip
        for index in (24, 25, 26):
            assert by_wavelength[axis[index]] == pytest.approx(
                linear_fill(axis, stored, 23, 27, index), rel=1e-12, abs=0
            )

    def test_gap_one_sample_wider_than_limit_is_kept_missing(self) -> None:
        """WP-1.3 AC5, R2, R5: 25 nm bracket against a 20 nm limit: NaN kept, never excluded."""
        axis, stored, gapped = self.with_gap(24, 27)
        result = run_ok(axis, gapped, options=ProcessingOptions(max_gap_nm=20.0))
        assert result.missing_ranges == ((500.0, 515.0, "not_finite"),)
        assert result.filled_ranges_nm == ()
        wavelength = result.grid.wavelength_nm
        in_gap = (wavelength >= 500.0) & (wavelength <= 515.0)
        assert in_gap.sum() == 4
        assert np.isnan(result.values[in_gap]).all()
        # Everything else is untouched and exactly the stored value.
        mask = np.isin(axis, wavelength[~in_gap])
        np.testing.assert_array_equal(result.values[~in_gap], stored[mask])

    def test_gap_at_the_start_is_not_extrapolated(self) -> None:
        """WP-1.3 AC5, R2: NaN at the first samples (400-410 nm) stays NaN; nothing is invented."""
        axis = source_axis(5.0, 400.0, 800.0)
        values = rho(axis)
        values[0:3] = np.nan  # 400, 405, 410 nm
        result = run_ok(axis, values)
        assert result.filled_ranges_nm == ()
        assert result.missing_ranges == ((400.0, 410.0, "not_finite"),)
        assert np.isnan(result.values[:3]).all()
        assert not np.isnan(result.values[3:]).any()

    def test_gap_at_the_end_is_not_extrapolated(self) -> None:
        """WP-1.3 AC5, R2: NaN at the last samples (790-800 nm) stays NaN."""
        axis = source_axis(5.0, 400.0, 800.0)
        values = rho(axis)
        values[-3:] = np.nan
        result = run_ok(axis, values)
        assert result.filled_ranges_nm == ()
        assert np.isnan(result.values[-3:]).all()

    def test_gap_reaching_the_grid_edge_from_outside_is_interior(self) -> None:
        """WP-1.3 AC5, R2: NaN at 400-405 nm is filled when 395 and 410 nm are measured."""
        axis = source_axis(5.0)
        values = rho(axis)
        stored = values.astype(np.float32).astype(np.float64)
        values[4:6] = np.nan  # 400 and 405 nm; bracket 395 to 410 nm = 15 nm
        result = run_ok(axis, values, options=ProcessingOptions(max_gap_nm=15.0))
        assert result.filled_ranges_nm == ((400.0, 410.0),)  # clipped to the grid span (400 nm)
        by_wavelength = dict(zip(result.grid.wavelength_nm.tolist(), result.values.tolist(),
                                 strict=True))  # fmt: skip
        assert by_wavelength[400.0] == pytest.approx(
            linear_fill(axis, stored, 3, 6, 4), rel=1e-12, abs=0
        )

    def test_leading_nan_outside_the_grid_is_ignored(self) -> None:
        """WP-1.3 AC5: NaN before the grid start, with a measured sample at the start, is no gap."""
        axis = source_axis(5.0)
        values = rho(axis)
        values[:4] = np.nan  # 380 to 395 nm; 400 nm is measured
        result = run_ok(axis, values)
        assert result.filled_ranges_nm == ()
        assert result.missing_ranges == ()
        wavelength = result.grid.wavelength_nm
        assert np.isnan(result.values[wavelength < 400.0]).all()  # in the window, not in the range
        assert not np.isnan(result.values[wavelength >= 400.0]).any()

    def test_two_gaps_each_recorded_in_order(self) -> None:
        """WP-1.3 AC5, R2: two narrow gaps are both filled by their own neighbours, in order."""
        axis, stored, gapped = self.with_gap(24, 24)
        gapped[40:41] = np.nan  # 580 nm
        result = run_ok(axis, gapped, options=ProcessingOptions(max_gap_nm=12.0))
        assert result.filled_ranges_nm == ((495.0, 505.0), (575.0, 585.0))
        by_wavelength = dict(zip(result.grid.wavelength_nm.tolist(), result.values.tolist(),
                                 strict=True))  # fmt: skip
        assert by_wavelength[axis[24]] == pytest.approx(
            linear_fill(axis, stored, 23, 25, 24), rel=1e-12, abs=0
        )
        assert by_wavelength[axis[40]] == pytest.approx(
            linear_fill(axis, stored, 39, 41, 40), rel=1e-12, abs=0
        )

    def test_one_narrow_and_one_wide_gap(self) -> None:
        """WP-1.3 AC5, R2: the narrow gap is filled and the wide one stays missing."""
        axis, _stored, gapped = self.with_gap(24, 24)
        gapped[50:56] = np.nan  # 630 to 655 nm, bracket 625 to 660 = 35 nm
        result = run_ok(axis, gapped, options=ProcessingOptions(max_gap_nm=12.0))
        assert result.filled_ranges_nm == ((495.0, 505.0),)
        assert result.missing_ranges == (
            (500.0, 500.0, "not_finite"),
            (630.0, 655.0, "not_finite"),
        )
        assert np.isnan(result.values).sum() == 6

    def test_all_nan_spectrum_is_rejected(self) -> None:
        """WP-1.3 AC5: an all-NaN spectrum is rejected with a reason, not filled with anything."""
        axis = source_axis(5.0)
        rejected = run_rejected(axis, np.full(axis.size, np.nan))
        assert rejected.reason is ReasonCode.INSUFFICIENT_COVERAGE
        assert "NaN" in rejected.detail

    def test_gap_width_is_recorded_in_nm_for_a_um_axis(self) -> None:
        """WP-1.3 AC5: gap positions are recorded in nm even when the source axis is um."""
        axis, _, gapped = self.with_gap(24, 24)
        result = run_ok(
            axis / 1000.0, gapped, unit="um", options=ProcessingOptions(max_gap_nm=12.0)
        )
        assert len(result.filled_ranges_nm) == 1
        assert result.filled_ranges_nm[0] == pytest.approx((495.0, 505.0), rel=1e-12, abs=0)

    def test_gap_filled_before_any_nm_limit_uses_wavelength_not_index(self) -> None:
        """WP-1.3 AC5: filling is linear in wavelength on a non-uniform axis, not in index."""
        # 1 nm samples, a missing sample at 596 nm and the next measured one at 603 nm: the
        # missing sample is 1 nm from its left neighbour and 7 nm from its right one.
        axis = np.concatenate(
            [source_axis(1.0, 380.0, 595.0), [596.0], source_axis(1.0, 603.0, 820.0)]
        )
        values = rho(axis)
        stored = values.astype(np.float32).astype(np.float64)
        index = int(np.flatnonzero(axis == 596.0)[0])
        values[index] = np.nan
        result = run_ok(axis, values)
        assert result.filled_ranges_nm == ((595.0, 603.0),)
        by_wavelength = dict(zip(result.grid.wavelength_nm.tolist(), result.values.tolist(),
                                 strict=True))  # fmt: skip
        assert by_wavelength[596.0] == pytest.approx(
            linear_fill(axis, stored, index - 1, index + 1, index), rel=1e-12, abs=0
        )
        # Index-linear would give the midpoint of the neighbours; the lambda-linear value
        # differs from it by 3/8 of the 8 nm change (about 7e-3), well above rounding.
        midpoint = 0.5 * (stored[index - 1] + stored[index + 1])
        assert abs(by_wavelength[596.0] - midpoint) > 1e-3


# ------------------------------------------------------------------------------------ AC6


def varied(axis: NDArray, level: float = 0.5) -> NDArray:
    """``level`` plus a ripple of amplitude 1e-3: not constant (a constant is refused), and far
    below the clip tolerance, the curvature limit and the noise threshold."""
    return level + 1.0e-3 * np.sin(axis / 37.0)


def flat_case(level: float = 0.5, step_nm: float = 5.0) -> tuple[NDArray, NDArray]:
    axis = source_axis(step_nm)
    return axis, varied(axis, level)


class TestRange:
    """WP-1.3 AC6 as changed by WP-1.3e (R1, R4): isolated out-of-range samples are marked
    missing instead of excluding the spectrum; clipping is done on the pack values (see
    ``test_missing_data.py``)."""

    def test_samples_within_tolerance_are_not_marked(self) -> None:
        """WP-1.3 AC6, R1: values just outside [0, 1] but within the tolerance stay in the data."""
        axis, values = flat_case(0.5)
        values[10] = -0.015
        values[30] = 1.01
        result = run_ok(axis, values)  # default tolerance 0.02
        assert result.missing_ranges == ()
        wavelength = result.grid.wavelength_nm.tolist()
        by_wavelength = dict(zip(wavelength, result.values.tolist(), strict=True))
        # not clipped here: clipping is done after resampling, on the pack values (R4)
        assert by_wavelength[430.0] == pytest.approx(-0.015, rel=0, abs=1e-7)
        assert by_wavelength[530.0] == pytest.approx(1.01, rel=0, abs=1e-7)

    def test_excursion_exactly_at_the_tolerance_is_not_marked(self) -> None:
        """WP-1.3 AC6, R1: an excursion equal to the tolerance is kept, on both sides."""
        # 0.25 and 1.25 are exact in binary, so the excursion is exactly the tolerance.
        axis, values = flat_case(0.5)
        values[10] = -0.25
        values[30] = 1.25
        result = run_ok(axis, values, options=ProcessingOptions(clip_tolerance=0.25))
        assert result.missing_ranges == ()

    def test_decimal_tolerance_is_honoured_for_a_value_written_with_it(self) -> None:
        """WP-1.3 AC6, R1: 1.02 with clip_tolerance 0.02 is kept (1.02 - 1 > 0.02 in binary)."""
        axis, values = flat_case(0.5)
        values[30] = 1.02
        options = ProcessingOptions(clip_tolerance=0.02)
        result = prepare(
            axis, values, grid=GRID, coverage_nm=None, options=options,
            grid_min_step_nm=10.0,
        )  # fmt: skip
        assert isinstance(result, Prepared)
        assert result.missing_ranges == ()

    @pytest.mark.parametrize(("value", "side"), [(1.2500001, "above"), (-0.2500001, "below")])
    def test_just_beyond_the_tolerance_is_marked_missing(self, value: float, side: str) -> None:
        """WP-1.3 AC6, R1: a sample 1.2e-7 beyond the tolerance becomes missing, not clipped."""
        # The step beyond the tolerance (1.2e-7) is the float32 spacing near 1.25: representable.
        axis, values = flat_case(0.5)
        values[30] = value
        result = run_ok(axis, values, options=ProcessingOptions(clip_tolerance=0.25))
        assert result.missing_ranges == ((530.0, 530.0, "out_of_range"),), side

    def test_values_beyond_tolerance_are_never_clipped_into_range(self) -> None:
        """WP-1.3 AC6, R1: a value 0.3 above 1 (tolerance 0.02) is marked missing, not set to 1."""
        axis, values = flat_case(0.5)
        values[30] = 1.3
        result = run_ok(axis, values, options=ProcessingOptions(max_gap_nm=20.0))
        assert result.missing_ranges == ((530.0, 530.0, "out_of_range"),)
        assert result.filled_ranges_nm == ((525.0, 535.0),)  # the neighbours' line, not 1.0
        by_wavelength = dict(zip(result.grid.wavelength_nm.tolist(), result.values.tolist(),
                                 strict=True))  # fmt: skip
        assert by_wavelength[530.0] == pytest.approx(0.5, rel=0, abs=2e-3)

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
        """WP-1.3 AC6, R1: percent data with median 1.0 (a 1 % surface) is refused as out of
        range: every 7th sample is 6.0, 14 % of the samples, above the 5 % limit."""
        axis, values = flat_case(1.0)
        values[::7] = 6.0
        assert run_rejected(axis, values).reason is ReasonCode.OUT_OF_RANGE

    @pytest.mark.parametrize("level", [0.0, 1.0])
    def test_constant_zero_and_one_are_refused(self, level: float) -> None:
        """WP-1.3e R6: all-0 and all-1 spectra are constants, refused with their own reason
        (they used to pass unchanged)."""
        axis = source_axis(5.0)
        rejected = run_rejected(axis, np.full(axis.size, level))
        assert rejected.reason is ReasonCode.CONSTANT_VALUES

    @pytest.mark.parametrize("sentinel", [-1.23e34, 1.23e34, -9999.0])
    def test_isolated_fill_sentinels_are_marked_missing_not_clipped(self, sentinel: float) -> None:
        """WP-1.3 AC6, R1: a sentinel such as -1.23e34 never becomes 0; it is missing (it
        excluded the spectrum before WP-1.3e)."""
        axis, values = smooth_case(5.0)
        values[30] = sentinel
        result = run_ok(axis, values, options=ProcessingOptions(max_gap_nm=12.0))
        assert result.missing_ranges == ((530.0, 530.0, "out_of_range"),)
        assert result.values.min() > -0.1  # nothing near the sentinel reaches the values

    def test_all_sentinel_spectrum_is_rejected(self) -> None:
        """WP-1.3 AC6: a spectrum made only of -1.23e34 is rejected (every sample out of range)."""
        axis = source_axis(5.0)
        assert run_rejected(axis, np.full(axis.size, -1.23e34)).reason is ReasonCode.OUT_OF_RANGE

    def test_only_the_working_window_is_checked(self) -> None:
        """WP-1.3 AC6 (module rule): values far outside the grid span do not decide the outcome."""
        axis = source_axis(5.0, 100.0, 1000.0)
        values = rho(axis)
        values[0] = 5.0  # 100 nm: 300 nm below the 400 nm grid start, outside the window
        result = run_ok(axis, values)
        assert result.missing_ranges == ()
        assert result.grid.start_nm > 100.0

    def test_marked_sample_is_filled_from_its_neighbours_not_from_itself(self) -> None:
        """WP-1.3 order, R1, R2: a sample marked out of range is replaced by the neighbours' line."""
        axis, values = flat_case(0.5)
        values[24] = 1.5  # 500 nm
        result = run_ok(axis, values, options=ProcessingOptions(max_gap_nm=12.0))
        by_wavelength = dict(zip(result.grid.wavelength_nm.tolist(), result.values.tolist(),
                                 strict=True))  # fmt: skip
        left, right = by_wavelength[495.0], by_wavelength[505.0]
        assert by_wavelength[500.0] == pytest.approx(0.5 * (left + right), rel=1e-12, abs=0)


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
        values = varied(axis)
        result = run_ok(axis, values)
        assert result.method == method
        assert result.step_ratio == pytest.approx(10.0 / step_nm, rel=1e-9, abs=0)

    def test_threshold_is_inclusive_and_configurable(self) -> None:
        """WP-1.3 AC7c: ratio exactly at the threshold rebins; just above the ratio interpolates."""
        # Step 2.5 nm is exact in binary: ratio is exactly 10 / 2.5 = 4.
        axis = source_axis(2.5)
        values = varied(axis)
        at = run_ok(axis, values, options=ProcessingOptions(rebin_min_step_ratio=4.0))
        above = run_ok(axis, values, options=ProcessingOptions(rebin_min_step_ratio=4.5))
        assert at.step_ratio == 4.0
        assert at.method == REBIN
        assert above.method == INTERPOLATE

    def test_largest_source_step_in_the_window_decides(self) -> None:
        """WP-1.3 AC7c: one 9 nm step in a 2 nm axis makes the source too coarse to rebin.

        9 nm is under the 10 nm gap limit, so it is a coarse sample step, not an axis hole.
        """
        axis = np.concatenate([source_axis(2.0, 380.0, 600.0), source_axis(2.0, 609.0, 819.0)])
        result = run_ok(axis, varied(axis))
        assert result.missing_ranges == ()
        assert result.step_ratio == pytest.approx(10.0 / 9.0, rel=1e-12, abs=0)
        assert result.method == INTERPOLATE

    def test_an_axis_hole_does_not_decide_the_method(self) -> None:
        """WP-1.3e R1, R3: a 12 nm hole in a 2 nm axis is missing, not a coarse step: rebin."""
        axis = np.concatenate([source_axis(2.0, 380.0, 600.0), source_axis(2.0, 612.0, 820.0)])
        result = run_ok(axis, varied(axis))
        assert result.missing_ranges == ((600.0, 612.0, "axis_hole"),)
        assert result.source_max_step_nm == 2.0
        assert result.method == REBIN

    def test_coarse_steps_outside_the_window_are_ignored(self) -> None:
        """WP-1.3 AC7c: a 40 nm step beyond the grid span does not stop a fine source rebinning."""
        axis = np.concatenate([[300.0, 340.0], source_axis(2.0, 380.0, 820.0), [860.0, 900.0]])
        result = run_ok(axis, varied(axis))
        assert result.method == REBIN
        assert result.step_ratio == 5.0

    @pytest.mark.parametrize(
        ("start_nm", "stop_nm"), [(405.0, 820.0), (380.0, 795.0), (405.0, 795.0)]
    )
    def test_source_one_sample_short_of_the_grid_is_kept_with_nan_at_the_end(
        self, start_nm: float, stop_nm: float
    ) -> None:
        """WP-1.3 AC7d as changed by WP-1.3e (R3, R5): a source stopping one 5 nm sample short
        at either end used to be excluded; it is kept, with NaN at the grid values it cannot
        reach (the old test asserted the exclusion)."""
        axis = source_axis(5.0, start_nm, stop_nm)
        prepared = run_ok(axis, varied(axis))
        pack = resample(prepared)
        wavelength = GRID.wavelength_nm
        assert np.isnan(pack[wavelength < start_nm]).all()
        assert np.isnan(pack[wavelength > stop_nm]).all()
        inside = (wavelength >= start_nm) & (wavelength <= stop_nm)
        assert np.isfinite(pack[inside]).all()

    def test_explicit_coverage_still_excludes_a_short_source(self) -> None:
        """WP-1.3 AC7d: Selection.coverage_nm, if given, is an extent requirement as before."""
        axis = source_axis(5.0, 405.0, 820.0)
        rejected = run_rejected(axis, varied(axis), coverage_nm=(400.0, 800.0))
        assert rejected.reason is ReasonCode.INSUFFICIENT_COVERAGE
        assert "[405, 820]" in rejected.detail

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

    def test_window_is_the_pack_range_plus_a_context_margin(self) -> None:
        """WP-1.3 AC7d, R1, R2: the working window extends 40 nm (half a 50 nm noise window,
        a 5 nm flank, the 10 nm gap limit) beyond the pack range, so a mark, a noise estimate or
        a fill at the edge of the range sees its neighbours."""
        axis = source_axis(5.0, 100.0, 1000.0)
        prepared = run_ok(axis, varied(axis))
        assert prepared.grid.start_nm == 360.0  # the last sample at or below 400 - 40
        assert prepared.grid.stop_nm == 840.0  # the first sample at or above 800 + 40
        assert prepared.source_min_nm == 100.0
        assert prepared.source_max_nm == 1000.0

    def test_unit_rounding_at_the_grid_end_does_not_lose_the_spectrum(self) -> None:
        """WP-1.3 AC7d: 1e7 / (1e7 / 1900) gives 1899.9999999999998 nm, still covering 1900."""
        grid = SpectralGrid.regular(1800.0, 1900.0, 10.0)
        wavelength_nm = np.arange(1790.0, 1901.0, 10.0)  # ends exactly at the grid end
        wavenumber = (NM_PER_CM / wavelength_nm)[::-1]
        converted, _ = axis_to_nm(
            wavenumber, varied(wavenumber).astype(np.float32), "cm-1", "reflectance"
        )
        assert converted[-1] < 1900.0  # the case is not trivial: rounding really moved it
        result = run_ok(wavenumber, varied(wavenumber), unit="cm-1", grid=grid)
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
    """The order the module applies: axis, window, scale, range, constant, marks, fills, method."""

    def test_clean_spectrum_records_nothing_done(self) -> None:
        """WP-1.3: a spectrum needing no repair lists no missing range and no fill."""
        axis, values = smooth_case(5.0)
        result = run_ok(axis, values)
        assert result.missing_ranges == ()
        assert result.filled_ranges_nm == ()
        assert result.fills_refused == 0
        assert not any(result.marked_samples.values())

    def test_record_lists_every_step_with_magnitudes(self) -> None:
        """WP-1.3, R7: a marked sample and a missing run are both recorded, with widths."""
        axis, values = smooth_case(5.0)
        values[10] = 1.5  # 430 nm, out of range
        values[60:62] = np.nan  # 680, 685 nm; bracket 675 to 690 nm
        result = run_ok(axis, values, options=ProcessingOptions(max_gap_nm=15.0))
        assert result.missing_ranges == (
            (430.0, 430.0, "out_of_range"),
            (680.0, 685.0, "not_finite"),
        )
        assert result.filled_ranges_nm == ((425.0, 435.0), (675.0, 690.0))
        assert result.marked_samples["out_of_range"] == 1
        assert result.marked_samples["not_finite"] == 2

    def test_explicit_coverage_is_checked_before_scale(self) -> None:
        """WP-1.3 order: with coverage_nm given, a percent-scaled spectrum lacking it reports
        coverage; without it (the default now) the scale check decides."""
        axis = source_axis(5.0, 405.0, 820.0)
        values = varied(axis, 50.0)
        assert (
            run_rejected(axis, values, coverage_nm=(400.0, 800.0)).reason
            is ReasonCode.INSUFFICIENT_COVERAGE
        )
        assert run_rejected(axis, values).reason is ReasonCode.SCALE_SUSPECT

    def test_out_of_range_exclusion_is_independent_of_gaps(self) -> None:
        """WP-1.3 order: many out-of-range samples exclude the spectrum whatever else it has."""
        axis, values = smooth_case(5.0)
        values[24:30] = np.nan
        values[40:60:2] = 1.5  # 10 of the 80 samples in the grid span: 12 %
        assert run_rejected(axis, values).reason is ReasonCode.OUT_OF_RANGE

    def test_missing_values_are_ignored_by_the_range_and_scale_checks(self) -> None:
        """WP-1.3 order: NaN gaps do not disturb the scale median or the range extrema."""
        axis, values = smooth_case(5.0)
        values[24:26] = np.nan
        result = run_ok(axis, values)
        assert {why for *_, why in result.missing_ranges} == {"not_finite"}

    def test_conversion_precedes_gap_limit(self) -> None:
        """WP-1.3 order: a 10 nm bracket on a um axis is compared with max_gap_nm in nm, not um."""
        axis, values = smooth_case(5.0)
        values[24] = np.nan
        tight = ProcessingOptions(max_gap_nm=9.0)
        assert run_ok(axis / 1000.0, values, unit="um", options=tight).filled_ranges_nm == ()
        loose = ProcessingOptions(max_gap_nm=11.0)
        assert run_ok(axis / 1000.0, values, unit="um", options=loose).filled_ranges_nm == (
            (495.0, 505.0),
        )


# ------------------------------------------------------------------------------ properties


@st.composite
def spectra(draw: st.DrawFn) -> tuple[NDArray, NDArray, ProcessingOptions]:
    """A smooth spectrum with a few NaN runs, axis holes and out-of-range spikes, plus options."""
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
    keep = np.ones(n, dtype=bool)
    for _ in range(draw(st.integers(0, 2))):  # holes in the axis
        first = draw(st.integers(0, n - 1))
        keep[first : first + draw(st.integers(1, 15))] = False
    if keep.sum() < 2:
        keep[:2] = True
    options = ProcessingOptions(
        max_gap_nm=draw(st.sampled_from([0.0, 5.0, 20.0, 60.0])),
        clip_tolerance=draw(st.sampled_from([0.0, 0.02, 0.05])),
        min_source_samples=draw(st.sampled_from([2, 10])),
    )
    return axis[keep], values[keep], options


@HYPOTHESIS
@given(spectra())
def test_accepted_spectra_satisfy_the_output_contract(
    case: tuple[NDArray, NDArray, ProcessingOptions],
) -> None:
    """WP-1.3 AC5-7 and WP-1.3e R1-R5 property: whatever is accepted lies within the clip
    tolerance, NaN is recorded as a missing range or an axis-hole margin, fills respect the gap
    limit, and the pack row is in [0, 1] with a measured fraction matching its NaN."""
    axis, values, options = case
    result = run(axis, values, options=options)
    if isinstance(result, Rejected):
        assert isinstance(result.reason, ReasonCode)
        assert result.detail.strip()
        return
    tolerance = options.clip_tolerance
    finite = result.values[~np.isnan(result.values)]
    assert finite.min() >= -tolerance * (1.0 + 1e-9)
    assert finite.max() <= 1.0 + tolerance * (1.0 + 1e-9)
    wavelength = result.grid.wavelength_nm
    in_pack = (wavelength >= GRID.start_nm) & (wavelength <= GRID.stop_nm)
    for x in wavelength[np.isnan(result.values) & in_pack]:
        assert any(lo <= x <= hi for lo, hi, _ in result.missing_ranges) or any(
            abs(x - lo) < 1e-3 or abs(x - hi) < 1e-3 for lo, hi, _ in result.missing_ranges
        ), x
    for left, right in result.filled_ranges_nm:
        assert 0.0 < right - left <= options.max_gap_nm * (1.0 + 1e-9)
    resampled = resample(result)
    assert resampled.shape == (GRID.size,)
    row = assess_pack_row(resampled, GRID, replace(options, min_measured_fraction=1e-9))
    if isinstance(row, Rejected):
        assert row.reason is ReasonCode.INSUFFICIENT_COVERAGE  # nothing measured at all
        return
    kept = row.values[~np.isnan(row.values)]
    assert kept.min() >= 0.0 and kept.max() <= 1.0
    assert (row.measured_fraction < 1.0) or not np.isnan(row.values).any()
    assert bool(np.isnan(row.values).any()) == (row.measured_fraction < 1.0)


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
            varied(axis),
            grid=grid,
            coverage_nm=None,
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
