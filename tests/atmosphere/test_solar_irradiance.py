"""WP-1.4 AC3: synthetic and measured extraterrestrial solar irradiance."""

from __future__ import annotations

import copy
import hashlib
import inspect
import io
import itertools
import math
import os
import pickle
import struct
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy import constants
from scipy.integrate import quad

import orss.atmosphere.solar_irradiance as solar_module
from orss.atmosphere.solar_irradiance import (
    SolarSpectrum,
    load_solar_irradiance_text,
    solar_irradiance_from_arrays,
    synthetic_solar_irradiance,
)
from orss.core import Quantity, SpectralGrid, Spectrum
from orss.errors import (
    InvalidSolarSpectrumError,
    SolarSpectrumFileError,
    SolarSpectrumFileNotFoundError,
)

H, C, K, SIGMA = constants.h, constants.c, constants.k, constants.Stefan_Boltzmann
WIEN_B_NM_K = 2897771.955  # Wien displacement constant, nm K (CODATA 2018: 2.897 771 955e-3 m K)

FloatArray = NDArray[np.float64]


def planck_per_nm(wavelength_nm: float, temperature_k: float) -> float:
    """Independent Planck radiance, W m-2 sr-1 nm-1, written from the textbook formula."""
    lam = wavelength_nm * 1e-9
    x = H * C / (lam * K * temperature_k)
    if x > 700.0:  # exp(x) would overflow; the radiance is below 1e-300 relative to the peak
        return 0.0
    return 2 * H * C**2 / lam**5 / math.expm1(x) * 1e-9


def expected_irradiance(
    wavelength_nm: float, tsi: float = 1361.0, temp: float = 5772.0, dist: float = 1.0
) -> float:
    return tsi * math.pi * planck_per_nm(wavelength_nm, temp) / (SIGMA * temp**4) / dist**2


GRID_1NM = SpectralGrid.regular(300.0, 1000.0, 1.0)


def full_bin_edges(grid: SpectralGrid) -> FloatArray:
    """Independent restatement of the bin rule: midpoints, symmetric end bins."""
    g = grid.wavelength_nm
    return np.concatenate(
        ([g[0] - 0.5 * (g[1] - g[0])], 0.5 * (g[:-1] + g[1:]), [g[-1] + 0.5 * (g[-1] - g[-2])])
    )


def planck_bin_mean(lo: float, hi: float, tsi: float = 1361.0, temp: float = 5772.0) -> float:
    """Independent oracle: adaptive quadrature of the Planck formula above over ``[lo, hi]``
    (relative tolerance 1e-13), divided by the width."""
    value = quad(
        lambda lam: expected_irradiance(lam, tsi, temp), lo, hi, epsabs=0, epsrel=1e-13, limit=200
    )[0]
    return value / (hi - lo)


class TestSyntheticSpectrum:
    def test_total_integral_over_all_wavelengths_is_tsi(self) -> None:
        """WP-1.4 AC3: the test's own continuous formula integrates to the TSI over
        1 nm to 1e6 nm, and the exact bin means of the analytic spectrum on a wide log grid,
        times the bin widths, sum to the same."""
        # quad on the oracle formula, split at decades for accuracy; 1e-6 is the stated target
        # and quad's own error estimate is ~1e-10 relative here.
        edges = [1.0, 100.0, 1e3, 1e4, 1e5, 1e6]
        oracle = sum(
            quad(lambda lam: expected_irradiance(lam), lo, hi, epsabs=0, epsrel=1e-12, limit=500)[0]
            for lo, hi in itertools.pairwise(edges)
        )
        assert oracle == pytest.approx(1361.0, rel=1e-6, abs=0)
        # Bin means times widths are exact integrals of the spectrum over [e_0, e_n]; the
        # bins start at ~1 nm (nothing below) and end at ~1e6 nm (the same cut as the oracle).
        log_grid = SpectralGrid(np.geomspace(1.0, 1e6, 100_001))
        values = synthetic_solar_irradiance().on_grid(log_grid).values
        edges_log = full_bin_edges(log_grid)
        total = float(np.sum(values * np.diff(edges_log)))
        assert total == pytest.approx(1361.0, rel=1e-6, abs=0)

    def test_distance_cannot_be_applied_here(self) -> None:
        """Item 1: the three constructors have no Earth-Sun distance parameter, so the
        spectrum is always at 1 AU and the distance cannot be applied twice."""
        for function in (
            synthetic_solar_irradiance,
            solar_irradiance_from_arrays,
            load_solar_irradiance_text,
        ):
            assert "earth_sun_distance_au" not in inspect.signature(function).parameters
        with pytest.raises(TypeError, match="earth_sun_distance_au"):
            synthetic_solar_irradiance(earth_sun_distance_au=0.983)  # type: ignore[call-arg]

    def test_peak_is_at_wien_wavelength(self) -> None:
        """WP-1.4 AC3: the maximum of the spectral irradiance per nm is at b/T."""
        grid = SpectralGrid.regular(300.0, 1000.0, 0.1)
        values = synthetic_solar_irradiance().on_grid(grid).values
        peak_nm = float(grid.wavelength_nm[int(np.argmax(values))])
        # Tolerance: the grid step (0.1 nm), as the brief states.
        assert abs(peak_nm - WIEN_B_NM_K / 5772.0) <= 0.1

    @pytest.mark.parametrize("wavelength_nm", [500.0, 300.0, 1000.0])
    def test_values_match_independent_formula(self, wavelength_nm: float) -> None:
        """WP-1.4 AC3 and WP-1.4h item 2: each value is the mean of
        E(lambda) = TSI pi B / (sigma T^4) over the point's full bin, against quad."""
        code = synthetic_solar_irradiance().on_grid(GRID_1NM)
        index = int(np.searchsorted(GRID_1NM.wavelength_nm, wavelength_nm))
        edges = full_bin_edges(GRID_1NM)
        # quad at 1e-13 against closed-form series: 1e-10 is far above both errors (the
        # measured worst case is 1e-12 for 1 nm bins).
        assert code.values[index] == pytest.approx(
            planck_bin_mean(edges[index], edges[index + 1]), rel=1e-10, abs=0
        )

    def test_tsi_scales_linearly(self) -> None:
        """WP-1.4 AC3: doubling the TSI doubles the spectrum."""
        base = synthetic_solar_irradiance().on_grid(GRID_1NM).values
        double = (
            synthetic_solar_irradiance(total_solar_irradiance_w_m2=2722.0).on_grid(GRID_1NM).values
        )
        # One multiplication by 2 is exact up to rounding of the scale factor: 1e-12.
        assert double == pytest.approx(2.0 * base, rel=1e-12, abs=0)

    def test_temperature_changes_shape(self) -> None:
        """A different temperature is used: the value matches the bin mean at 6000 K."""
        values = synthetic_solar_irradiance(temperature_k=6000.0).on_grid(GRID_1NM).values
        index = int(np.searchsorted(GRID_1NM.wavelength_nm, 500.0))
        edges = full_bin_edges(GRID_1NM)
        assert values[index] == pytest.approx(
            planck_bin_mean(edges[index], edges[index + 1], temp=6000.0), rel=1e-10, abs=0
        )

    def test_provenance_and_quantity(self) -> None:
        """WP-1.4 AC3: the result says it is synthetic and carries a label; it is analytic
        and holds no grid."""
        result = synthetic_solar_irradiance()
        assert isinstance(result, SolarSpectrum)
        assert result.is_synthetic is True
        assert result.is_analytic is True
        assert result.spectrum is None
        assert result.label == "synthetic Planck 5772 K, TSI 1361 W m-2"
        assert result.on_grid(GRID_1NM).quantity is Quantity.IRRADIANCE
        assert result.on_grid(GRID_1NM).grid == GRID_1NM
        assert "AU" not in result.label  # the spectrum is at 1 AU, whatever the label says

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"total_solar_irradiance_w_m2": 0.0},
            {"total_solar_irradiance_w_m2": -1.0},
            {"temperature_k": float("nan")},
            {"temperature_k": 0.0},
            {"temperature_k": float("inf")},
            {"temperature_k": True},
            {"temperature_k": "5772"},
            {"temperature_k": None},
            {"temperature_k": 1j},
            {"temperature_k": 10**400},
            {"temperature_k": np.array([5772.0])},
            {"total_solar_irradiance_w_m2": 10**400},
            {"total_solar_irradiance_w_m2": np.float64("nan")},
        ],
    )
    def test_invalid_arguments(self, kwargs: dict[str, object]) -> None:
        """WP-1.4 AC3, item 7: non-positive, non-finite, non-numeric, complex, array and
        too-large arguments are refused with the package's own exception."""
        with pytest.raises(InvalidSolarSpectrumError):
            synthetic_solar_irradiance(**kwargs)  # type: ignore[arg-type]

    def test_grid_must_be_a_grid(self) -> None:
        """Item 7: a non-grid is an InvalidSolarSpectrumError, not an AttributeError."""
        with pytest.raises(InvalidSolarSpectrumError, match="SpectralGrid"):
            synthetic_solar_irradiance().on_grid([400.0, 500.0])  # type: ignore[arg-type]

    def test_non_finite_result_is_refused(self) -> None:
        """Item 7: parameters whose bin means overflow (a 1e8 K blackbody peaks near 0.03 nm,
        where the spectral density is ~20 TSI per nm) raise the package error, not a warning."""
        grid = SpectralGrid.regular(0.02, 0.05, 0.001)
        hot = synthetic_solar_irradiance(total_solar_irradiance_w_m2=1e308, temperature_k=1e8)
        with pytest.raises(InvalidSolarSpectrumError, match="not finite"):
            hot.on_grid(grid)

    def test_first_bin_must_be_above_zero_nanometres(self) -> None:
        """Item 2: a grid whose first bin would start at or below 0 nm is refused."""
        with pytest.raises(InvalidSolarSpectrumError, match="above 0 nm"):
            synthetic_solar_irradiance().on_grid(SpectralGrid([1.0, 3.0, 5.0]))

    def test_covers_any_grid(self) -> None:
        """Item 2: an analytic spectrum needs no coverage: any grid above 0 nm works, far
        outside the visible too (zero deep in the Wien tail)."""
        far = SpectralGrid.regular(1.0, 3.0, 0.5)
        values = synthetic_solar_irradiance().on_grid(far).values
        # t = hc/(lambda k T) > 3000 beyond 800: the Wien tail is exactly zero in the series.
        assert (values == 0.0).all()
        infrared = SpectralGrid.regular(1e5, 1.1e5, 100.0)
        assert (synthetic_solar_irradiance().on_grid(infrared).values > 0.0).all()


def analytic(wl: FloatArray | float) -> FloatArray:
    """Positive, strongly curved: period 8 nm, so a bin average differs from a point value
    by about 2.5 % (sinc(pi/8)), which a swap of rebin and interpolate would show."""
    result: FloatArray = 100.0 + 50.0 * np.sin(2 * np.pi * np.asarray(wl) / 8.0)
    return result


def fine_source() -> tuple[FloatArray, FloatArray]:
    wl = np.arange(290.0, 1010.0 + 1e-9, 0.1)
    return wl, analytic(wl)


class TestMeasuredSpectrum:
    def test_fine_source_conserves_bin_integrals(self) -> None:
        """WP-1.4 AC3: a 0.1 nm spectrum brought to a 1 nm grid keeps each bin's integral."""
        wl, irr = fine_source()
        source = solar_irradiance_from_arrays(wl, irr, label="analytic")
        result = source.on_grid(GRID_1NM)
        expected = bin_average_of_function(lambda x: float(analytic(x)), GRID_1NM)
        # Linear-interpolation error of a 0.1 nm source: <= h^2 max|f''| / 8 = 0.01 * 30.8 / 8
        # = 0.039 absolute on values >= 50, i.e. 8e-4 relative; 1e-3 is that rounded up, and
        # 25x smaller than the 2.5 % difference between a bin mean and a point value.
        assert result.values == pytest.approx(expected, rel=1e-3, abs=0)
        assert source.is_synthetic is False
        assert source.is_analytic is False
        assert source.label == "analytic"
        # The integral is conserved: sum(value * 1 nm) is the integral over the covered span
        # [299.5, 1000.5]. Interpolation error integrates to ~ h^2/12 (f'(b) - f'(a)) = 0.07
        # of 7e4: 1e-6; 1e-5 is margin.
        total = quad(
            lambda x: float(analytic(x)), 299.5, 1000.5, epsabs=0, epsrel=1e-12, limit=500
        )[0]
        assert float(result.values.sum()) == pytest.approx(total, rel=1e-5, abs=0)

    def test_keeps_its_own_samples(self) -> None:
        """Item 2: a tabulated spectrum is not tied to a grid: it keeps the samples it was
        given."""
        wl, irr = fine_source()
        source = solar_irradiance_from_arrays(wl, irr, label="analytic")
        assert source.spectrum is not None
        assert np.array_equal(source.spectrum.grid.wavelength_nm, wl)
        assert np.array_equal(source.spectrum.values, irr)

    def test_coarse_source_is_interpolated(self) -> None:
        """WP-1.4 AC3: a 10 nm source on a 1 nm grid is interpolated linearly (point values)."""
        wl = np.arange(290.0, 1010.0 + 1e-9, 10.0)
        irr = 2.0 + 0.01 * wl  # linear: linear interpolation is exact, a staircase is not
        result = solar_irradiance_from_arrays(wl, irr, label="coarse").on_grid(GRID_1NM)
        # Linear interpolation of a linear function is exact up to rounding: 1e-12.
        assert result.values == pytest.approx(2.0 + 0.01 * GRID_1NM.wavelength_nm, rel=1e-12, abs=0)

    def test_equal_spacing_is_the_three_point_average(self) -> None:
        """Item 2: a source with the grid's step and nodes at the grid points is not returned
        as is (there is no same-grid exception): each value is the bin average of its linear
        interpolant, 3/4 of the point plus 1/8 of each neighbour."""
        wl = np.arange(290.0, 1010.0 + 1e-9, 1.0)
        irr = analytic(wl)
        # Source nodes at integer nm, grid points at integer nm: each bin [k-1/2, k+1/2] of
        # the hat-function interpolant is 3/4 y_k + 1/8 (y_{k-1} + y_{k+1}) (areas of the
        # trapezoids over [k-1/2, k] and [k, k+1/2]: each is (y_k + (y_k+y_nb)/2)/2 * 1/2).
        index = np.searchsorted(wl, GRID_1NM.wavelength_nm)
        expected = 0.75 * irr[index] + 0.125 * (irr[index - 1] + irr[index + 1])
        result = solar_irradiance_from_arrays(wl, irr, label="same").on_grid(GRID_1NM)
        # Pure arithmetic of 5 doubles: 1e-12 relative is far above rounding.
        assert result.values == pytest.approx(expected, rel=1e-12, abs=0)

    @pytest.mark.parametrize(
        ("wl", "irr", "match"),
        [
            (np.arange(400.0, 900.0, 1.0), np.ones(500), "needs"),  # does not cover 300-1000
            (np.arange(310.0, 1100.0, 1.0), None, "needs"),  # starts after the grid start
            (np.arange(200.0, 990.0, 1.0), None, "needs"),  # ends before the grid end
        ],
    )
    def test_uncovered_bins_are_refused_by_on_grid(
        self, wl: FloatArray, irr: FloatArray | None, match: str
    ) -> None:
        """WP-1.4 AC3: a tabulated spectrum that does not cover the grid's bins is refused
        when it is put on the grid (not when it is built)."""
        irradiance = np.ones(wl.size) if irr is None else irr
        source = solar_irradiance_from_arrays(wl, irradiance, label="short")
        with pytest.raises(InvalidSolarSpectrumError, match=match):
            source.on_grid(GRID_1NM)

    @pytest.mark.parametrize(
        ("wl", "irr", "match"),
        [
            (np.arange(290.0, 1011.0, 1.0), -np.ones(721), "irradiance_w_m2_nm"),  # negative
            (np.arange(290.0, 1011.0, 1.0), np.full(721, np.nan), "finite"),  # NaN irradiance
            (np.r_[np.nan, np.arange(291.0, 1011.0, 1.0)], np.ones(721), "finite"),  # NaN axis
            (np.r_[np.arange(290.0, 600.0), np.arange(599.0, 1000.0)], None, "increasing"),
            (np.linspace(0.29, 1.01, 721), None, "micrometres"),  # um axis
            (np.arange(290.0, 1011.0, 1.0), np.ones(700), "same length"),
            (np.array([500.0]), np.array([1.0]), "at least 2"),
            (np.ones((2, 2)) * 500, np.ones((2, 2)), "1-D"),
            (np.r_[0.0, np.arange(290.0, 1011.0, 1.0)], None, "> 0"),
            (np.array([300.0, np.nextafter(300.0, 301.0), 1000.0]), np.ones(3), "valid axis"),
        ],
    )
    def test_invalid_arrays(self, wl: FloatArray, irr: FloatArray | None, match: str) -> None:
        """WP-1.4 AC3: bad measured spectra raise the specific exception."""
        irradiance = np.ones(wl.size) if irr is None else irr
        with pytest.raises(InvalidSolarSpectrumError, match=match):
            solar_irradiance_from_arrays(wl, irradiance, label="bad")

    def test_non_numeric_array_and_bad_label(self) -> None:
        """WP-1.4 AC3: non-numeric input and an empty label are refused."""
        with pytest.raises(InvalidSolarSpectrumError, match="real numbers"):
            solar_irradiance_from_arrays(["a", "b"], [1.0, 2.0], label="x")
        wl, irr = fine_source()
        with pytest.raises(InvalidSolarSpectrumError, match="label"):
            solar_irradiance_from_arrays(wl, irr, label=" ")
        with pytest.raises(InvalidSolarSpectrumError, match="real numbers"):
            solar_irradiance_from_arrays([10**400, 10**401], [1.0, 2.0], label="x")

    def test_zero_irradiance_allowed(self) -> None:
        """WP-1.4 AC3: irradiance >= 0 includes zero (dark bands inside absorption lines)."""
        wl = np.arange(290.0, 1011.0, 10.0)
        result = solar_irradiance_from_arrays(wl, np.zeros(wl.size), label="zero").on_grid(GRID_1NM)
        assert not result.values.any()


class TestTextLoader:
    def test_round_trip(self, tmp_path: Path) -> None:
        """WP-1.4 AC3: a file with comments, blanks, commas and spaces loads like arrays."""
        wl = np.arange(290.0, 1011.0, 10.0)
        irr = 2.0 + 0.01 * wl
        lines = ["# header comment", ""]
        for i, (a, b) in enumerate(zip(wl, irr, strict=True)):
            sep = ", " if i % 2 else "   "
            lines.append(f"{float(a)!r}{sep}{float(b)!r}  # row {i}")
        path = tmp_path / "sun.txt"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        loaded = load_solar_irradiance_text(path)
        direct = solar_irradiance_from_arrays(wl, irr, label="x")
        # repr round-trips floats exactly, so the two paths run identical arithmetic.
        assert loaded.spectrum is not None
        assert direct.spectrum is not None
        assert np.array_equal(loaded.spectrum.values, direct.spectrum.values)
        assert np.array_equal(loaded.spectrum.grid.wavelength_nm, wl)
        assert loaded.label == "measured, sun.txt"
        assert loaded.is_synthetic is False

    def test_custom_label(self, tmp_path: Path) -> None:
        """WP-1.4 AC3: a caller-supplied label is kept."""
        path = tmp_path / "sun.txt"
        path.write_text("290 1\n1010 1\n", encoding="utf-8")
        assert load_solar_irradiance_text(path, label="Mine 2020").label == "Mine 2020"

    def test_malformed_line_number(self, tmp_path: Path) -> None:
        """WP-1.4 AC3: a malformed line is reported with its 1-based line number."""
        path = tmp_path / "bad.txt"
        path.write_text("# c\n290 1\n\n500 abc\n1010 1\n", encoding="utf-8")
        with pytest.raises(SolarSpectrumFileError, match="line 4"):
            load_solar_irradiance_text(path)

    @pytest.mark.parametrize("line", ["500", "500 1 2", "500 nan", "inf 1", "1_0 2"])
    def test_other_malformed_lines(self, tmp_path: Path, line: str) -> None:
        """WP-1.4 AC3: wrong column count, NaN/inf and underscored numbers are malformed."""
        path = tmp_path / "bad.txt"
        path.write_text(f"290 1\n{line}\n1010 1\n", encoding="utf-8")
        with pytest.raises(SolarSpectrumFileError, match="line 2"):
            load_solar_irradiance_text(path)

    def test_too_few_rows(self, tmp_path: Path) -> None:
        """WP-1.4 AC3: fewer than two data rows is an error."""
        path = tmp_path / "short.txt"
        path.write_text("# only a comment\n500 1\n", encoding="utf-8")
        with pytest.raises(SolarSpectrumFileError, match="at least 2"):
            load_solar_irradiance_text(path)

    def test_missing_file_and_directory(self, tmp_path: Path) -> None:
        """WP-1.4 AC3: a missing path or a directory raises the not-found error."""
        with pytest.raises(SolarSpectrumFileNotFoundError):
            load_solar_irradiance_text(tmp_path / "nope.txt")
        with pytest.raises(SolarSpectrumFileNotFoundError):
            load_solar_irradiance_text(tmp_path)

    def test_size_limit_small(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Item 3: a file above the size bound is refused (bound lowered for the test)."""
        path = tmp_path / "big.txt"
        path.write_text("290 1\n1010 1\n", encoding="utf-8")
        monkeypatch.setattr(solar_module, "MAX_SOLAR_FILE_BYTES", 5)
        with pytest.raises(SolarSpectrumFileError, match="limit"):
            load_solar_irradiance_text(path)

    def test_size_limit_real_constant_sparse_file(self, tmp_path: Path) -> None:
        """Item 3: with the real limit (64 MiB), a sparse file one byte over it is refused
        by the bounded read; a sparse file exactly at the limit is read (and then fails as
        not-numbers, which proves it was not refused for its size)."""
        assert solar_module.MAX_SOLAR_FILE_BYTES == 64 * 2**20
        over = tmp_path / "over.txt"
        with over.open("wb") as handle:
            handle.truncate(solar_module.MAX_SOLAR_FILE_BYTES + 1)
        with pytest.raises(SolarSpectrumFileError, match="larger than the limit"):
            load_solar_irradiance_text(over)
        under = tmp_path / "under.txt"
        with under.open("wb") as handle:
            handle.truncate(solar_module.MAX_SOLAR_FILE_BYTES - 1024)
        with pytest.raises(SolarSpectrumFileError, match="line 1"):
            load_solar_irradiance_text(under)

    def test_read_itself_is_bounded(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Item 3: the loader never asks the opened file for more than limit + 1 bytes, so a
        file that grows after (or lies about) a size check cannot exhaust memory."""
        path = tmp_path / "grows.txt"
        path.write_text("290 1\n1010 1\n", encoding="utf-8")
        requested: list[int | None] = []

        class Endless(io.RawIOBase):
            """A file that never ends and reports no size."""

            def read(self, size: int | None = -1) -> bytes:
                requested.append(size)
                if size is None or size < 0:
                    raise AssertionError("unbounded read of an opened file")
                return b"1" * size

        real_open = Path.open

        def fake_open(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            if self == path:
                return Endless()
            return real_open(self, mode, *args, **kwargs)

        monkeypatch.setattr(Path, "open", fake_open)
        with pytest.raises(SolarSpectrumFileError, match="larger than the limit"):
            load_solar_irradiance_text(path)
        assert requested == [solar_module.MAX_SOLAR_FILE_BYTES + 1]

    def test_utf8_byte_order_mark_is_accepted(self, tmp_path: Path) -> None:
        """Item 3: a file saved with a UTF-8 BOM (as Excel and Notepad do) loads; without
        the BOM handling the first token would be '\ufeff290' and line 1 malformed."""
        path = tmp_path / "bom.txt"
        path.write_bytes(b"\xef\xbb\xbf290 1\n500 2\n1010 3\n")
        loaded = load_solar_irradiance_text(path)
        # Away from the kink at 500 nm the bins lie on one linear piece, so the bin average
        # is the value at the point: 1 + (400 - 290) / 210 at 400 nm and
        # 2 + (700 - 500) / 510 at 700 nm, to rounding.
        values = loaded.on_grid(GRID_1NM).values
        assert values[100] == pytest.approx(1.0 + 110.0 / 210.0, rel=1e-12, abs=0)
        assert values[400] == pytest.approx(2.0 + 200.0 / 510.0, rel=1e-12, abs=0)

    def test_unreadable_file_and_bad_path_type(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Item 7: an OSError while reading and a non-path argument are the package's errors."""
        path = tmp_path / "locked.txt"
        path.write_text("290 1\n1010 1\n", encoding="utf-8")

        def deny(self: Path, *args: Any, **kwargs: Any) -> Any:
            raise PermissionError("denied")

        monkeypatch.setattr(Path, "open", deny)
        with pytest.raises(SolarSpectrumFileError, match="cannot read"):
            load_solar_irradiance_text(path)
        with pytest.raises(InvalidSolarSpectrumError, match="path"):
            load_solar_irradiance_text(123)  # type: ignore[arg-type]

    def test_not_utf8(self, tmp_path: Path) -> None:
        """WP-1.4 AC3: binary content is refused with the file error."""
        path = tmp_path / "bin.txt"
        path.write_bytes(b"\xff\xfe\x00\x01")
        with pytest.raises(SolarSpectrumFileError, match="UTF-8"):
            load_solar_irradiance_text(path)

    def test_data_errors_propagate(self, tmp_path: Path) -> None:
        """WP-1.4 AC3: valid syntax with invalid data raises the data error."""
        path = tmp_path / "um.txt"
        path.write_text("0.29 1\n1.01 1\n", encoding="utf-8")
        with pytest.raises(InvalidSolarSpectrumError, match="micrometres"):
            load_solar_irradiance_text(path)


# ------------------------------------------------------------------ SolarSpectrum class


def make_source(
    x: FloatArray, y: FloatArray, label: str = "t", *, synthetic: bool = False
) -> SolarSpectrum:
    return SolarSpectrum(Spectrum(SpectralGrid(x), y, Quantity.IRRADIANCE), label, synthetic)


class TestSolarSpectrumValidation:
    GOOD = Spectrum(SpectralGrid(np.array([400.0, 500.0, 600.0])), [1.0, 2.0, 3.0], "irradiance")

    def test_valid(self) -> None:
        """Item 1: a valid spectrum constructs; the fields are kept."""
        s = SolarSpectrum(self.GOOD, "lab", True)
        assert (s.label, s.is_synthetic, s.spectrum) == ("lab", True, self.GOOD)

    @pytest.mark.parametrize(
        ("spectrum", "match"),
        [
            (np.array([1.0, 2.0, 3.0]), "orss.core.Spectrum"),
            (
                Spectrum(SpectralGrid(np.array([400.0, 500.0, 600.0])), [1, 2, 3], "radiance"),
                "irradiance",
            ),
            (
                Spectrum(SpectralGrid(np.array([400.0, 500.0, 600.0])), [1, 2, 3], "reflectance"),
                "irradiance",
            ),
            (
                Spectrum(
                    SpectralGrid(np.array([400.0, 500.0, 600.0])), [1, np.nan, 3], "irradiance"
                ),
                "finite",
            ),
            (
                Spectrum(SpectralGrid(np.array([400.0, 500.0, 600.0])), [1, -2, 3], "irradiance"),
                ">= 0",
            ),
            (
                Spectrum(
                    SpectralGrid(np.array([400.0, 500.0, 600.0])), np.ones((2, 3)), "irradiance"
                ),
                "1-D",
            ),
        ],
    )
    def test_bad_spectrum(self, spectrum: object, match: str) -> None:
        """Item 1: the wrapped object must be an irradiance Spectrum, 1-D, finite, >= 0."""
        with pytest.raises(InvalidSolarSpectrumError, match=match):
            SolarSpectrum(spectrum, "lab", False)  # type: ignore[arg-type]

    @pytest.mark.parametrize("label", ["", "   ", None, 3, b"x"])
    def test_bad_label(self, label: object) -> None:
        """Item 1: the label is a non-empty string."""
        with pytest.raises(InvalidSolarSpectrumError, match="label"):
            SolarSpectrum(self.GOOD, label, False)  # type: ignore[arg-type]

    @pytest.mark.parametrize("flag", [1, 0, "yes", None, np.bool_(True)])
    def test_bad_flag(self, flag: object) -> None:
        """Item 1: is_synthetic is a real bool (1 and numpy's bool are not)."""
        with pytest.raises(InvalidSolarSpectrumError, match="is_synthetic"):
            SolarSpectrum(self.GOOD, "lab", flag)  # type: ignore[arg-type]

    def test_pickle_rebuilds_through_the_constructor(self) -> None:
        """Item 5: a pickle round trip is equal; a pickle whose label was tampered with to an
        empty string fails validation on load."""
        original = SolarSpectrum(self.GOOD, "provenance", True)
        assert pickle.loads(pickle.dumps(original)) == original  # noqa: S301
        payload = pickle.dumps(original)
        assert b"provenance" in payload
        tampered = payload.replace(b"provenance", b"          ")  # same length: valid pickle
        with pytest.raises(InvalidSolarSpectrumError, match="label"):
            pickle.loads(tampered)  # noqa: S301

    def test_copy_and_deepcopy_return_the_same_object(self) -> None:
        """Item 5: the object is immutable, so copies are the object itself."""
        s = SolarSpectrum(self.GOOD, "lab", False)
        assert copy.copy(s) is s
        assert copy.deepcopy(s) is s


class TestDigest:
    def encode(self, s: SolarSpectrum) -> str:
        """The documented encoding, written again from the docstring of ``digest``."""
        h = hashlib.sha256()

        def text(t: str) -> None:
            b = t.encode()
            h.update(len(b).to_bytes(8, "big") + b)

        def arr(a: FloatArray) -> None:
            h.update(a.ndim.to_bytes(8, "big"))
            for e in a.shape:
                h.update(e.to_bytes(8, "big"))
            h.update(b"".join(struct.pack("<d", float(v) + 0.0) for v in a.ravel()))

        text("orss.atmosphere.solar.v1")
        text(s.label)
        arr(s.spectrum.grid.wavelength_nm)
        arr(s.spectrum.values)
        h.update(b"\x01" if s.is_synthetic else b"\x00")
        return h.hexdigest()

    def test_matches_documented_encoding(self) -> None:
        """Item 1: the digest is the SHA-256 of the documented byte encoding."""
        s = make_source(np.array([400.0, 500.0, 600.0]), np.array([1.0, 2.0, 3.0]), "lab")
        assert s.digest() == self.encode(s)

    def test_every_component_matters(self) -> None:
        """Item 1: label, grid, values and the synthetic flag each change the digest."""
        x, y = np.array([400.0, 500.0, 600.0]), np.array([1.0, 2.0, 3.0])
        base = make_source(x, y).digest()
        assert make_source(x, y).digest() == base
        assert make_source(x, y, "other").digest() != base
        assert make_source(x + 1.0, y).digest() != base
        assert make_source(x, y + 0.001).digest() != base
        assert make_source(x, y, synthetic=True).digest() != base

    def test_negative_zero_equals_zero(self) -> None:
        """Item 1: equal spectra (-0.0 == 0.0) have equal digests."""
        x = np.array([400.0, 500.0, 600.0])
        assert (
            make_source(x, np.array([0.0, 1.0, 2.0])).digest()
            == make_source(x, np.array([-0.0, 1.0, 2.0])).digest()
        )

    def test_independent_of_pythonhashseed(self) -> None:
        """Item 1: the digest is the same in processes with different PYTHONHASHSEED."""
        script = textwrap.dedent(
            """
            import numpy as np
            from orss.atmosphere.solar_irradiance import synthetic_solar_irradiance
            from orss.core import SpectralGrid
            print(synthetic_solar_irradiance().digest())
            """
        )
        results = set()
        for seed in ("1", "98765"):
            out = subprocess.run(
                [sys.executable, "-c", script],
                env={**os.environ, "PYTHONHASHSEED": seed},
                capture_output=True,
                text=True,
                check=True,
                timeout=120,
            )
            results.add(out.stdout.strip())
        assert results == {synthetic_solar_irradiance().digest()}


# ------------------------------------------------------------------------------ on_grid


def spectrum_of(f: Any, x: FloatArray) -> SolarSpectrum:
    return make_source(x, np.asarray(f(x), dtype=float))


def bin_average_of_function(f: Any, grid: SpectralGrid) -> FloatArray:
    """Independent oracle: quad of the analytic function over each full bin (symmetric end
    bins), divided by the bin width."""
    g = grid.wavelength_nm
    edges = np.concatenate(
        ([g[0] - 0.5 * (g[1] - g[0])], 0.5 * (g[:-1] + g[1:]), [g[-1] + 0.5 * (g[-1] - g[-2])])
    )
    return np.array(
        [
            quad(f, lo, hi, epsabs=0, epsrel=1e-13, limit=200)[0] / (hi - lo)
            for lo, hi in itertools.pairwise(edges)
        ]
    )


def bin_average_of_interpolant(x: FloatArray, y: FloatArray, grid: SpectralGrid) -> FloatArray:
    """Independent oracle for the *definition*: quad of ``numpy.interp`` over each full bin,
    split at the source nodes inside the bin (where the integrand has kinks)."""
    g = grid.wavelength_nm
    edges = np.concatenate(
        ([g[0] - 0.5 * (g[1] - g[0])], 0.5 * (g[:-1] + g[1:]), [g[-1] + 0.5 * (g[-1] - g[-2])])
    )
    out = []
    for lo, hi in itertools.pairwise(edges):
        kinks = x[(x > lo) & (x < hi)]
        out.append(
            quad(
                lambda t: float(np.interp(t, x, y)),
                lo,
                hi,
                points=list(kinks) or None,
                epsabs=0,
                epsrel=1e-13,
                limit=500,
            )[0]
            / (hi - lo)
        )
    return np.array(out)


def smooth(wl: FloatArray | float) -> FloatArray:
    """100 + 50 sin(2 pi wl / 8): max |f''| = 50 (2 pi / 8)^2 = 30.8 nm^-2."""
    return analytic(wl)


SMOOTH_F2 = 50.0 * (2 * math.pi / 8.0) ** 2


class TestOnGrid:
    GRID = SpectralGrid.regular(400.0, 500.0, 1.0)

    @pytest.mark.parametrize("step", [0.05, 0.1, 0.25, 0.5, 1.0, 2.0])
    def test_against_quad_of_the_analytic_spectrum(self, step: float) -> None:
        """Item 2: the result is the bin average of the analytic spectrum within the linear
        interpolation error, for source steps from far finer to coarser than the grid."""
        x = np.arange(380.0, 520.0 + 1e-9, step)
        got = spectrum_of(smooth, x).on_grid(self.GRID).values
        exact = bin_average_of_function(lambda t: float(smooth(t)), self.GRID)
        # |avg of I(f) - avg of f| <= max |f - I(f)| <= h^2 max|f''| / 8 (linear interpolation
        # error bound), h the source step.
        bound = step**2 * SMOOTH_F2 / 8.0
        assert np.max(np.abs(got - exact)) <= bound
        if step <= 0.25:  # not vacuous: a point sample misses by more than 3x the bound
            point = smooth(self.GRID.wavelength_nm)
            assert np.max(np.abs(point - exact)) > 3 * bound

    @pytest.mark.parametrize("step", [0.07, 0.3, 1.0, 3.7])
    def test_implements_its_definition_exactly(self, step: float) -> None:
        """Item 2: the value equals quad of the linear interpolant over the full bin."""
        x = np.arange(370.0, 530.0, step)
        y = smooth(x)
        got = make_source(x, y).on_grid(self.GRID).values
        expected = bin_average_of_interpolant(x, y, self.GRID)
        # Exact trapezoids against adaptive quad with epsrel 1e-13: agree to ~1e-12.
        assert got == pytest.approx(expected, rel=1e-11, abs=0)

    def test_bin_integral_is_conserved(self) -> None:
        """Item 2: the bin integral is conserved: the sum of value * width over the grid is the
        integral of the interpolant over [first edge, last edge], to rounding."""
        x = np.arange(380.0, 520.0 + 1e-9, 0.1)
        y = smooth(x)
        got = make_source(x, y).on_grid(self.GRID).values
        total = float(np.sum(got * 1.0))  # every bin is 1 nm wide
        exact = quad(
            lambda t: float(np.interp(t, x, y)),
            399.5,
            500.5,
            points=list(x[(x > 399.5) & (x < 500.5)]),
            limit=2000,
            epsabs=0,
            epsrel=1e-13,
        )[0]
        # Sum of 101 values each good to ~1e-15 relative.
        assert total == pytest.approx(exact, rel=1e-12, abs=0)

    def test_end_bins_are_full_bins(self) -> None:
        """Item 2: on a linear spectrum every value, ends included, equals the spectrum at the
        point (rebin's half end bins would be off by a quarter step times the slope)."""
        grid = SpectralGrid.regular(400.0, 500.0, 10.0)
        x = np.arange(380.0, 520.0 + 1e-9, 0.5)
        got = make_source(x, 2.0 + 0.01 * x).on_grid(grid).values
        # A bin average of a linear function is its centre value: rounding only, 1e-12.
        assert got == pytest.approx(2.0 + 0.01 * grid.wavelength_nm, rel=1e-12, abs=0)

    def test_source_on_the_same_grid_is_smoothed_like_any_other(self) -> None:
        """WP-1.4h item 2: there is no same-grid exception: a source whose samples are exactly
        the grid's is resampled by the same bin mean (3/4, 1/8, 1/8), not returned unchanged."""
        grid = SpectralGrid.regular(390.0, 510.0, 1.0)
        solar = make_source(grid.wavelength_nm, smooth(grid.wavelength_nm))
        inner = SpectralGrid.regular(400.0, 500.0, 1.0)
        out = solar.on_grid(inner)
        y = solar.spectrum.values  # type: ignore[union-attr]
        expected = 0.75 * y[10:-10] + 0.125 * (y[9:-11] + y[11:-9])
        assert out.values == pytest.approx(expected, rel=1e-12, abs=0)
        assert not np.array_equal(out.values, y[10:-10])  # the sine is smoothed visibly
        assert out.quantity is Quantity.IRRADIANCE

    def test_continuity_as_the_source_step_crosses_the_old_switch(self) -> None:
        """Item 2(a): changing the source step from 0.25 to 0.2500001 of the grid step changes
        the result by no more than the nodes' shift warrants (the old rule jumped by 8 %)."""
        grid = SpectralGrid.regular(400.0, 440.0, 1.0)
        period = 3.0
        f = lambda t: 100.0 + 50.0 * np.sin(2 * np.pi * np.asarray(t) / period)  # noqa: E731
        results = []
        for step in (0.25, 0.2500001):
            x = np.arange(380.0, 460.0, step)
            results.append(make_source(x, f(x)).on_grid(grid).values)
        # Node k moves by k * 1e-7 nm <= 320 * 1e-7 = 3.2e-5 nm; the interpolant changes by at
        # most max|f'| times that: 50 * 2 pi / 3 * 3.2e-5 = 3.4e-3 absolute (and so does the
        # average of it). The old switch gave |point - bin average| ~ 8.7 absolute.
        shift_bound = 50.0 * 2 * math.pi / period * 320 * 1e-7
        assert np.max(np.abs(results[0] - results[1])) <= shift_bound
        point_minus_average = np.max(np.abs(f(grid.wavelength_nm) - results[0]))
        assert point_minus_average > 100 * shift_bound  # the test can see a switch

    def test_sweep_of_source_step_is_smooth(self) -> None:
        """Item 2(a): sweeping the source step from 0.2 to 0.3 of the grid step in 41 small
        increments, every result stays within the interpolation error of the analytic bin
        average: a switch from bin average to point value (error ~ 8.7) would break it."""
        grid = SpectralGrid.regular(400.0, 440.0, 1.0)
        period = 3.0
        f = lambda t: 100.0 + 50.0 * np.sin(2 * np.pi * np.asarray(t) / period)  # noqa: E731
        exact = bin_average_of_function(lambda t: float(f(t)), grid)
        f2 = 50.0 * (2 * math.pi / period) ** 2
        previous = None
        for step in np.linspace(0.2, 0.3, 41):
            x = np.arange(380.0, 460.0, step)
            got = make_source(x, f(x)).on_grid(grid).values
            # Linear interpolation error bound h^2 max|f''| / 8.
            assert np.max(np.abs(got - exact)) <= step**2 * f2 / 8.0
            if previous is not None:
                # Consecutive results (step changes by 0.0025) differ by less than twice that
                # bound at the largest step: no jump.
                assert np.max(np.abs(got - previous)) <= 2 * 0.3**2 * f2 / 8.0
            previous = got

    def test_mixed_resolution_source(self) -> None:
        """Item 2(b): a source finer than the grid below 600 nm and coarser above it. A narrow
        line in the fine region is averaged (equivalent width kept); the coarse region
        reproduces the linear spectrum; and every bin equals the definition (quad of the
        interpolant), so one rule serves both regions."""
        grid = SpectralGrid.regular(450.0, 750.0, 10.0)

        def f(t: FloatArray | float) -> FloatArray:
            t = np.asarray(t, dtype=float)
            line = 0.8 * np.exp(-0.5 * ((t - 500.0) / 0.4) ** 2)
            result: FloatArray = 1.0 + 0.001 * (t - 450.0) - line * (t < 600.0)
            return result

        fine = np.arange(440.0, 600.0, 0.05)
        coarse = np.arange(600.0, 800.0 + 1e-9, 25.0)
        x = np.concatenate((fine, coarse))
        y = f(x)
        got = make_source(x, y).on_grid(grid).values
        # Definition, all bins:
        assert got == pytest.approx(bin_average_of_interpolant(x, y, grid), rel=1e-10, abs=0)
        wl = grid.wavelength_nm
        # The line sits at the centre of the bin at 500 nm: equivalent width
        # 0.8 * 0.4 * sqrt(2 pi) = 0.8021 nm over 10 nm. Continuum there: 1.05 on average.
        i500 = int(np.argmin(np.abs(wl - 500.0)))
        width = 0.8 * 0.4 * math.sqrt(2 * math.pi)
        # erf factor: the +-5 nm window holds the whole line (12.5 sigma): 1 to 1e-30.
        assert got[i500] == pytest.approx(1.05 - width / 10.0, rel=1e-4, abs=0)
        assert abs(float(f(500.0)) - got[i500]) > 0.5  # a point sample would be far off
        # Coarse region (>= 610 nm, bins wholly beyond the last fine node, f linear): exact.
        far = wl >= 620.0
        assert got[far] == pytest.approx(f(wl[far]), rel=1e-12, abs=0)

    def test_narrow_line_is_averaged_not_point_sampled(self) -> None:
        """Item 2: a source finer than the grid keeps a line's equivalent width."""
        grid = SpectralGrid.regular(700.0, 800.0, 10.0)
        sigma, depth = 0.4, 0.8
        x = np.arange(680.0, 820.0 + 1e-9, 0.05)
        y = 1.0 - depth * np.exp(-0.5 * ((x - 760.0) / sigma) ** 2)
        got = make_source(x, y).on_grid(grid).values
        i = int(np.argmin(np.abs(grid.wavelength_nm - 760.0)))
        # Closed form: the bin is 755-765, +-12.5 sigma around the line, so the Gaussian
        # integral is the full sigma sqrt(2 pi) to 1e-30.
        expected = 1.0 - depth * sigma * math.sqrt(2 * math.pi) / 10.0
        # The 0.05 nm linear interpolant of a Gaussian of sigma 0.4 has an integral error of
        # ~(h/sigma)^2/24 of the line ~ 6e-4 of 0.08: 5e-5 absolute; rel 1e-4 is 2x that.
        assert got[i] == pytest.approx(expected, rel=1e-4, abs=0)
        assert 1.0 - depth * 1.0 < got[i] - 0.5  # the point value is 0.2: nowhere near

    def test_chunk_of_a_regular_grid_equals_the_whole(self) -> None:
        """Item 2(c): computing a contiguous chunk of a regular grid alone gives the same
        values, end points included (on a regular grid the chunk's symmetric end bins are the
        full grid's bins), to the rounding of the bin edges."""
        full = SpectralGrid.regular(400.0, 500.0, 10.0)
        x = np.arange(380.0, 520.0 + 1e-9, 0.3)
        solar = make_source(x, smooth(x))
        whole = solar.on_grid(full).values
        chunk = SpectralGrid(full.wavelength_nm[3:8])
        part = solar.on_grid(chunk).values
        # The chunk's end edges, w0 - step/2 and w_last + step/2, equal the whole grid's
        # midpoints up to 1 ulp of 450 nm (5.7e-14 nm); times the slope 39 /nm over the 10 nm
        # width, relative to values >= 50: 5e-15; 1e-10 is margin for the summation.
        assert part == pytest.approx(whole[3:8], rel=1e-10, abs=0)

    def test_chunk_of_an_irregular_grid_interior_is_bitwise_equal(self) -> None:
        """Item 2(c): on an irregular grid the interior points of a chunk (whose neighbours
        are the same) are identical to the whole grid's. End-bin convention: the first and
        last point of the *chunk* have symmetric bins using the adjacent step, which differ
        from the whole grid's bins unless the grid is regular, so only interior points are
        compared."""
        wl = np.array([400.0, 403.0, 410.0, 411.0, 425.0, 430.0, 441.0, 460.0, 462.0, 480.0])
        x = np.arange(380.0, 500.0 + 1e-9, 0.37)
        solar = make_source(x, smooth(x))
        whole = solar.on_grid(SpectralGrid(wl)).values
        part = solar.on_grid(SpectralGrid(wl[2:8])).values
        assert np.array_equal(part[1:-1], whole[3:7])
        # The chunk's end values differ (so the test does distinguish the conventions):
        assert part[0] != whole[2]

    def test_value_depends_only_on_its_own_bin(self) -> None:
        """Item 2: the value at a grid point does not change when the source is altered outside
        that point's bin."""
        grid = SpectralGrid.regular(400.0, 500.0, 10.0)
        x = np.arange(380.0, 520.0 + 1e-9, 0.5)
        y = smooth(x)
        y2 = y.copy()
        y2[x > 470.0] *= 3.0  # the bin of the 450 nm point is [445, 455]
        a = make_source(x, y).on_grid(grid).values
        b = make_source(x, y2).on_grid(grid).values
        near = grid.wavelength_nm <= 460.0  # bins end at or below 465; the change is above 470
        assert np.array_equal(a[near], b[near])
        assert not np.array_equal(a[~near], b[~near])

    def test_source_not_covering_the_end_half_bins_is_refused(self) -> None:
        """Item 2: a source that spans the grid's points but not the half step beyond them is
        refused, and the message says what is needed."""
        grid = SpectralGrid.regular(400.0, 500.0, 10.0)  # bins reach 395 and 505
        for lo, hi, needle in (
            (400.0, 520.0, "395.0-505.0"),  # does not reach 395
            (380.0, 500.0, "395.0-505.0"),  # does not reach 505
            (396.0, 504.0, "395.0-505.0"),  # 1 nm short at the top only
        ):
            x = np.arange(lo, hi + 1e-9, 0.5)
            with pytest.raises(InvalidSolarSpectrumError, match=needle):
                make_source(x, smooth(x)).on_grid(grid)
        x = np.arange(394.0, 506.0, 0.5)  # covers with 1 nm to spare at both ends
        assert make_source(x, smooth(x)).on_grid(grid).values.shape == (grid.size,)

    def test_not_a_grid(self) -> None:
        """Item 7: a non-grid argument is the package's error."""
        x = np.arange(380.0, 520.0, 1.0)
        with pytest.raises(InvalidSolarSpectrumError, match="SpectralGrid"):
            make_source(x, smooth(x)).on_grid(np.array([400.0, 410.0]))  # type: ignore[arg-type]

    def test_constant_spectrum_is_unchanged(self) -> None:
        """Item 2: a constant spectrum is returned unchanged for any sampling."""
        grid = SpectralGrid(np.array([400.0, 407.0, 420.0, 433.0]))
        x = np.array([390.0, 401.3, 415.0, 430.2, 445.0])
        got = make_source(x, np.full(5, 3.5)).on_grid(grid).values
        # Sum of trapezoid areas of a constant: rounding, 1e-14 relative.
        assert got == pytest.approx(np.full(4, 3.5), rel=1e-14, abs=0)

    def test_peak_precision_at_large_sources(self) -> None:
        """Item 2: a 1e5-sample source onto a 2000-point grid runs in bounded time and agrees
        with quad of the analytic function at the bin level."""
        grid = SpectralGrid.regular(400.0, 2400.0, 1.0)
        x = np.arange(395.0, 2405.0, 0.02)
        got = make_source(x, 100.0 + 50.0 * np.sin(x / 7.0)).on_grid(grid).values
        centre = grid.wavelength_nm
        # Exact bin mean of sin(t/7) over [c - 1/2, c + 1/2]: 14 sin(1/14) sin(c/7).
        exact = 100.0 + 50.0 * 14.0 * math.sin(1.0 / 14.0) * np.sin(centre / 7.0)
        # Interpolation error h^2 max|f''| / 8 = 0.02^2 * 50/49 / 8 = 5e-5 absolute on >= 50.
        assert got == pytest.approx(exact, rel=1e-6, abs=0)


# ------------------------------------------------------------ WP-1.4h item 2: chunk consistency


def line_rich(wl: FloatArray) -> FloatArray:
    """A continuum with 60 narrow lines (sigma 0.15 nm, depth 70 %) at pseudo-random but fixed
    positions: a spectrum that a 1 nm resampling smooths visibly (2 % of its bin means)."""
    rng = np.random.default_rng(np.random.SeedSequence(20240117).spawn(1)[0])
    centres = rng.uniform(380.0, 920.0, 60)
    out = 100.0 + 0.05 * (wl - 400.0)
    for c in centres:
        out = out * (1.0 - 0.7 * np.exp(-0.5 * ((wl - c) / 0.15) ** 2))
    return out


RUN_GRID = SpectralGrid.regular(400.0, 900.0, 1.0)
LINE_WL = np.arange(395.0, 905.0 + 1e-9, 0.05)  # covers the run grid's bins with margin


def _kinds() -> dict[str, SolarSpectrum]:
    sine_wl = np.arange(395.0, 905.0 + 1e-9, 1.0)  # exactly the run grid's step and nodes
    return {
        "analytic Planck": synthetic_solar_irradiance(),
        "tabulated line-rich 0.05 nm": solar_irradiance_from_arrays(
            LINE_WL, line_rich(LINE_WL), label="lines"
        ),
        "tabulated sine on the run grid's own nodes": solar_irradiance_from_arrays(
            sine_wl, 100.0 + 50.0 * np.sin(2.0 * np.pi * sine_wl / 8.0), label="sine"
        ),
        "tabulated line-rich on the run grid's own nodes": solar_irradiance_from_arrays(
            sine_wl, line_rich(sine_wl), label="lines-1nm"
        ),
    }


KINDS = _kinds()


class TestChunkConsistency:
    """WP-1.4h item 2: the value at a grid point depends only on the source and that bin."""

    @pytest.mark.parametrize("kind", list(KINDS))
    @pytest.mark.parametrize(
        ("lo", "hi"),
        [(10, 50), (0, 40), (RUN_GRID.size - 40, RUN_GRID.size), (200, 201 + 1), (0, 2)],
        ids=["interior", "first chunk", "last chunk", "two points", "first two points"],
    )
    def test_chunk_equals_the_slice_of_the_whole(self, kind: str, lo: int, hi: int) -> None:
        """WP-1.4h item 2: on_grid(G[a:b]) equals on_grid(G)[a:b], first and last chunks
        included. The two compute the same bins up to the rounding of the bin edges (the
        chunk's end edge is w0 - step/2, the whole's is (w[-1] + w0)/2: they differ by at
        most 1 ulp of 900 nm = 1.1e-13 nm); the value moves by slope * 1e-13 relative to
        values >= 30, below 1e-12; the series for the Planck means loses 2e-15 * lambda /
        width = 1e-12 more. 1e-9 is margin."""
        source = KINDS[kind]
        whole = source.on_grid(RUN_GRID).values
        chunk = source.on_grid(SpectralGrid(RUN_GRID.wavelength_nm[lo:hi])).values
        assert chunk == pytest.approx(whole[lo:hi], rel=1e-9, abs=0)

    @pytest.mark.parametrize(
        "kind",
        [
            "tabulated sine on the run grid's own nodes",
            "tabulated line-rich on the run grid's own nodes",
        ],
    )
    def test_the_whole_grid_is_smoothed_not_returned_raw(self, kind: str) -> None:
        """WP-1.4h item 2 (guards against restoring the same-grid exception): for sources
        that sit on the run grid's own nodes, the whole-grid result differs from the raw
        samples by the smoothing (more than 1 % somewhere)."""
        source = KINDS[kind]
        assert source.spectrum is not None
        whole = source.on_grid(RUN_GRID).values
        raw = np.interp(
            RUN_GRID.wavelength_nm, source.spectrum.grid.wavelength_nm, source.spectrum.values
        )
        assert np.max(np.abs(whole / raw - 1.0)) > 0.01

    @pytest.mark.parametrize("kind", list(KINDS))
    def test_one_ulp_move_of_a_grid_point_changes_values_continuously(self, kind: str) -> None:
        """WP-1.4h item 2: moving one grid point by one ulp changes every value by less
        than 1e-9 relative (the old rule jumped by 2 % to 9 % between 'same grid' and not)."""
        source = KINDS[kind]
        wl = RUN_GRID.wavelength_nm.copy()
        before = source.on_grid(SpectralGrid(wl)).values
        wl[250] = np.nextafter(wl[250], np.inf)
        after = source.on_grid(SpectralGrid(wl)).values
        # a 1.1e-13 nm shift of two bin edges: relative change of at most slope * shift
        # / value ~ 1e-13; the Planck series adds ~1e-12 of rounding: 1e-9 is margin and is
        # 7 orders below the old jump.
        assert after == pytest.approx(before, rel=1e-9, abs=0)

    def test_a_source_on_exactly_the_grid_span_is_refused_for_the_whole_grid(self) -> None:
        """WP-1.4h item 2: documented rule for tabulated spectra: they must cover half a step
        beyond the grid. A source with samples exactly on the grid's points does not."""
        exact = solar_irradiance_from_arrays(
            RUN_GRID.wavelength_nm, np.ones(RUN_GRID.size), label="exact"
        )
        with pytest.raises(InvalidSolarSpectrumError, match=r"399\.5"):
            exact.on_grid(RUN_GRID)
        assert exact.on_grid(SpectralGrid(RUN_GRID.wavelength_nm[1:-1])).values.shape == (499,)

    @pytest.mark.parametrize("temperature_k", [300.0, 1000.0, 5772.0, 20000.0])
    def test_planck_bin_means_against_quad_across_regimes(self, temperature_k: float) -> None:
        """WP-1.4h item 2: the closed-form bin means against scipy.integrate.quad of the
        Planck formula, in the Wien tail, around the series switch (t = 2), the peak and the
        Rayleigh-Jeans tail, for bins of 1e-3 to 1e-1 of the wavelength. quad at 1e-13
        relative; the series is good to 2e-15 * lambda / width <= 2e-12 here, so 1e-10."""
        peak = WIEN_B_NM_K / temperature_k
        switch = H * C / (K * temperature_k * 2.0) * 1e9  # t = 2, nm
        solar = synthetic_solar_irradiance(temperature_k=temperature_k)
        for centre in (0.3 * peak, 0.8 * peak, peak, switch, 3.0 * switch, 30.0 * switch):
            for fraction in (1e-3, 1e-2, 1e-1):
                step = centre * fraction
                grid = SpectralGrid(centre + step * np.arange(-3.0, 4.0))
                got = solar.on_grid(grid).values
                edges = full_bin_edges(grid)
                ref = np.array(
                    [
                        planck_bin_mean(edges[i], edges[i + 1], temp=temperature_k)
                        for i in range(grid.size)
                    ]
                )
                assert got == pytest.approx(ref, rel=1e-10, abs=0)

    def test_a_bin_straddling_the_series_switch(self) -> None:
        """WP-1.4h item 2: the three branches (both ends below t = 2, straddling, both above)
        agree with quad, with a bin that has t = 2 strictly inside it."""
        switch = H * C / (K * 5772.0 * 2.0) * 1e9
        grid = SpectralGrid(np.array([switch - 40.0, switch, switch + 40.0]))
        got = synthetic_solar_irradiance().on_grid(grid).values
        edges = full_bin_edges(grid)
        ref = [planck_bin_mean(edges[i], edges[i + 1]) for i in range(3)]
        assert got == pytest.approx(ref, rel=1e-11, abs=0)
        # bin 0 is wholly below t = 2's wavelength (t > 2), bin 1 contains it, bin 2 is above
        assert edges[1] < switch < edges[2]
