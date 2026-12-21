"""WP-1.4 AC3: synthetic and measured extraterrestrial solar irradiance."""

from __future__ import annotations

import itertools
import math
from pathlib import Path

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
from orss.core import Quantity, SpectralGrid, integrate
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


class TestSyntheticSpectrum:
    def test_total_integral_over_all_wavelengths_is_tsi(self) -> None:
        """WP-1.4 AC3: the test's own continuous formula integrates to the TSI over
        1 nm to 1e6 nm, and the code's values on a wide log grid integrate to the same."""
        # quad on the oracle formula, split at decades for accuracy; 1e-6 is the stated target
        # and quad's own error estimate is ~1e-10 relative here.
        edges = [1.0, 100.0, 1e3, 1e4, 1e5, 1e6]
        oracle = sum(
            quad(lambda lam: expected_irradiance(lam), lo, hi, epsabs=0, epsrel=1e-12, limit=500)[0]
            for lo, hi in itertools.pairwise(edges)
        )
        assert oracle == pytest.approx(1361.0, rel=1e-6, abs=0)
        # Trapezoid on a 1e5-point log grid: error ~ (dln(lambda))^2 / 12 ~ 1e-9 relative,
        # well inside the 1e-6 target.
        log_grid = SpectralGrid(np.geomspace(1.0, 1e6, 100_001))
        code = synthetic_solar_irradiance(log_grid).spectrum
        assert float(integrate(code)) == pytest.approx(1361.0, rel=1e-6, abs=0)

    def test_inverse_square_distance_scaling(self) -> None:
        """WP-1.4 AC2/AC3: at 0.983 AU the irradiance is 1/0.983^2 times larger."""
        at_1 = synthetic_solar_irradiance(GRID_1NM).spectrum.values
        at_near = synthetic_solar_irradiance(GRID_1NM, earth_sun_distance_au=0.983).spectrum.values
        # Same arithmetic up to one extra division: a few ulp, 1e-12 is generous.
        assert at_near / at_1 == pytest.approx(np.full(GRID_1NM.size, 1 / 0.983**2), rel=1e-12)

    def test_peak_is_at_wien_wavelength(self) -> None:
        """WP-1.4 AC3: the maximum of the spectral irradiance per nm is at b/T."""
        grid = SpectralGrid.regular(300.0, 1000.0, 0.1)
        values = synthetic_solar_irradiance(grid).spectrum.values
        peak_nm = float(grid.wavelength_nm[int(np.argmax(values))])
        # Tolerance: the grid step (0.1 nm), as the brief states.
        assert abs(peak_nm - WIEN_B_NM_K / 5772.0) <= 0.1

    @pytest.mark.parametrize("wavelength_nm", [500.0, 300.0, 1000.0])
    def test_values_match_independent_formula(self, wavelength_nm: float) -> None:
        """WP-1.4 AC3: E(lambda) = TSI pi B / (sigma T^4)."""
        code = synthetic_solar_irradiance(GRID_1NM).spectrum
        index = int(np.searchsorted(GRID_1NM.wavelength_nm, wavelength_nm))
        # Two algebraically equal forms of Planck's law differ by ~1e-13; 1e-10 is margin.
        assert code.values[index] == pytest.approx(
            expected_irradiance(wavelength_nm), rel=1e-10, abs=0
        )

    def test_tsi_scales_linearly(self) -> None:
        """WP-1.4 AC3: doubling the TSI doubles the spectrum."""
        base = synthetic_solar_irradiance(GRID_1NM).spectrum.values
        double = synthetic_solar_irradiance(
            GRID_1NM, total_solar_irradiance_w_m2=2722.0
        ).spectrum.values
        # One multiplication by 2 is exact up to rounding of the scale factor: 1e-12.
        assert double == pytest.approx(2.0 * base, rel=1e-12, abs=0)

    def test_temperature_changes_shape(self) -> None:
        """A different temperature is used: the value matches the formula at 6000 K."""
        values = synthetic_solar_irradiance(GRID_1NM, temperature_k=6000.0).spectrum.values
        index = int(np.searchsorted(GRID_1NM.wavelength_nm, 500.0))
        assert values[index] == pytest.approx(
            expected_irradiance(500.0, temp=6000.0), rel=1e-10, abs=0
        )

    def test_provenance_and_quantity(self) -> None:
        """WP-1.4 AC3: the result says it is synthetic and carries a label."""
        result = synthetic_solar_irradiance(GRID_1NM)
        assert isinstance(result, SolarSpectrum)
        assert result.is_synthetic is True
        assert result.label == "synthetic Planck 5772 K, TSI 1361 W m-2"
        assert result.spectrum.quantity is Quantity.IRRADIANCE
        assert result.spectrum.grid == GRID_1NM
        near = synthetic_solar_irradiance(GRID_1NM, earth_sun_distance_au=0.983)
        assert near.label.endswith("at 0.983 AU")

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"total_solar_irradiance_w_m2": 0.0},
            {"total_solar_irradiance_w_m2": -1.0},
            {"temperature_k": float("nan")},
            {"temperature_k": 0.0},
            {"earth_sun_distance_au": float("inf")},
            {"earth_sun_distance_au": True},
            {"earth_sun_distance_au": "1"},
        ],
    )
    def test_invalid_arguments(self, kwargs: dict[str, object]) -> None:
        """WP-1.4 AC3: non-positive, non-finite or non-numeric arguments are refused."""
        with pytest.raises(InvalidSolarSpectrumError):
            synthetic_solar_irradiance(GRID_1NM, **kwargs)  # type: ignore[arg-type]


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
        result = solar_irradiance_from_arrays(wl, irr, GRID_1NM, label="analytic")
        edges = GRID_1NM.bin_edges_nm
        expected = np.array(
            [
                quad(lambda x: float(analytic(x)), lo, hi, epsabs=0, epsrel=1e-12)[0] / (hi - lo)
                for lo, hi in itertools.pairwise(edges)
            ]
        )
        # rebin treats each 0.1 nm sample as its bin mean: error per bin <= (kh)^2/24 * 50 / 100
        # ~ 1.3e-4 plus the staircase at the bin edges; 1e-3 is 25x smaller than the 2.5 %
        # difference between a bin mean and a point value that a wrong operation would give.
        assert result.spectrum.values == pytest.approx(expected, rel=1e-3, abs=0)
        assert result.is_synthetic is False
        assert result.label == "analytic"
        # The total over the grid span is conserved to a tighter tolerance (errors average out).
        total = quad(
            lambda x: float(analytic(x)), 300.0, 1000.0, epsabs=0, epsrel=1e-12, limit=500
        )[0]
        assert float(integrate(result.spectrum)) == pytest.approx(total, rel=1e-4, abs=0)

    def test_coarse_source_is_interpolated(self) -> None:
        """WP-1.4 AC3: a 10 nm source on a 1 nm grid is interpolated linearly (point values)."""
        wl = np.arange(290.0, 1010.0 + 1e-9, 10.0)
        irr = 2.0 + 0.01 * wl  # linear: linear interpolation is exact, a staircase is not
        result = solar_irradiance_from_arrays(wl, irr, GRID_1NM, label="coarse")
        # Linear interpolation of a linear function is exact up to rounding: 1e-12.
        assert result.spectrum.values == pytest.approx(
            2.0 + 0.01 * GRID_1NM.wavelength_nm, rel=1e-12, abs=0
        )

    def test_equal_spacing_uses_interpolation(self) -> None:
        """WP-1.4 AC3: same spacing as the grid is the interpolation branch (exact at nodes)."""
        wl = np.arange(290.0, 1010.0 + 1e-9, 1.0)
        irr = analytic(wl)
        result = solar_irradiance_from_arrays(wl, irr, GRID_1NM, label="same")
        index = np.searchsorted(wl, GRID_1NM.wavelength_nm)
        # Nodes coincide with grid points; interpolation returns them (to rounding 1e-12).
        assert result.spectrum.values == pytest.approx(irr[index], rel=1e-12, abs=0)

    def test_distance_scaling(self) -> None:
        """WP-1.4 AC2/AC3: values are divided by d^2."""
        wl = np.arange(290.0, 1010.0 + 1e-9, 10.0)
        irr = 2.0 + 0.01 * wl
        near = solar_irradiance_from_arrays(
            wl, irr, GRID_1NM, earth_sun_distance_au=0.983, label="x"
        )
        far = solar_irradiance_from_arrays(wl, irr, GRID_1NM, label="x")
        assert near.spectrum.values == pytest.approx(
            far.spectrum.values / 0.983**2, rel=1e-12, abs=0
        )

    @pytest.mark.parametrize(
        ("wl", "irr", "match"),
        [
            (np.arange(400.0, 900.0, 1.0), np.ones(500), "cover"),  # does not cover 300-1000
            (np.arange(310.0, 1100.0, 1.0), None, "cover"),  # starts after the grid start
            (np.arange(200.0, 990.0, 1.0), None, "cover"),  # ends before the grid end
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
            solar_irradiance_from_arrays(wl, irradiance, GRID_1NM, label="bad")

    def test_non_numeric_array_and_bad_label(self) -> None:
        """WP-1.4 AC3: non-numeric input and an empty label are refused."""
        with pytest.raises(InvalidSolarSpectrumError, match="real numbers"):
            solar_irradiance_from_arrays(["a", "b"], [1.0, 2.0], GRID_1NM, label="x")
        wl, irr = fine_source()
        with pytest.raises(InvalidSolarSpectrumError, match="label"):
            solar_irradiance_from_arrays(wl, irr, GRID_1NM, label=" ")
        with pytest.raises(InvalidSolarSpectrumError, match="earth_sun_distance_au"):
            solar_irradiance_from_arrays(wl, irr, GRID_1NM, earth_sun_distance_au=0.0, label="x")

    def test_zero_irradiance_allowed(self) -> None:
        """WP-1.4 AC3: irradiance >= 0 includes zero (dark bands inside absorption lines)."""
        wl = np.arange(290.0, 1011.0, 10.0)
        result = solar_irradiance_from_arrays(wl, np.zeros(wl.size), GRID_1NM, label="zero")
        assert not result.spectrum.values.any()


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
        loaded = load_solar_irradiance_text(path, GRID_1NM, earth_sun_distance_au=0.99)
        direct = solar_irradiance_from_arrays(
            wl, irr, GRID_1NM, earth_sun_distance_au=0.99, label="x"
        )
        # repr round-trips floats exactly, so the two paths run identical arithmetic.
        assert loaded.spectrum.values == pytest.approx(direct.spectrum.values, rel=1e-14, abs=0)
        assert loaded.label == "measured, sun.txt"
        assert loaded.is_synthetic is False

    def test_custom_label(self, tmp_path: Path) -> None:
        """WP-1.4 AC3: a caller-supplied label is kept."""
        path = tmp_path / "sun.txt"
        path.write_text("290 1\n1010 1\n", encoding="utf-8")
        assert load_solar_irradiance_text(path, GRID_1NM, label="Mine 2020").label == "Mine 2020"

    def test_malformed_line_number(self, tmp_path: Path) -> None:
        """WP-1.4 AC3: a malformed line is reported with its 1-based line number."""
        path = tmp_path / "bad.txt"
        path.write_text("# c\n290 1\n\n500 abc\n1010 1\n", encoding="utf-8")
        with pytest.raises(SolarSpectrumFileError, match="line 4"):
            load_solar_irradiance_text(path, GRID_1NM)

    @pytest.mark.parametrize("line", ["500", "500 1 2", "500 nan", "inf 1", "1_0 2"])
    def test_other_malformed_lines(self, tmp_path: Path, line: str) -> None:
        """WP-1.4 AC3: wrong column count, NaN/inf and underscored numbers are malformed."""
        path = tmp_path / "bad.txt"
        path.write_text(f"290 1\n{line}\n1010 1\n", encoding="utf-8")
        with pytest.raises(SolarSpectrumFileError, match="line 2"):
            load_solar_irradiance_text(path, GRID_1NM)

    def test_too_few_rows(self, tmp_path: Path) -> None:
        """WP-1.4 AC3: fewer than two data rows is an error."""
        path = tmp_path / "short.txt"
        path.write_text("# only a comment\n500 1\n", encoding="utf-8")
        with pytest.raises(SolarSpectrumFileError, match="at least 2"):
            load_solar_irradiance_text(path, GRID_1NM)

    def test_missing_file_and_directory(self, tmp_path: Path) -> None:
        """WP-1.4 AC3: a missing path or a directory raises the not-found error."""
        with pytest.raises(SolarSpectrumFileNotFoundError):
            load_solar_irradiance_text(tmp_path / "nope.txt", GRID_1NM)
        with pytest.raises(SolarSpectrumFileNotFoundError):
            load_solar_irradiance_text(tmp_path, GRID_1NM)

    def test_size_limit(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """WP-1.4 AC3: a file above the size bound is refused before it is read."""
        path = tmp_path / "big.txt"
        path.write_text("290 1\n1010 1\n", encoding="utf-8")
        monkeypatch.setattr(solar_module, "MAX_SOLAR_FILE_BYTES", 5)
        with pytest.raises(SolarSpectrumFileError, match="limit"):
            load_solar_irradiance_text(path, GRID_1NM)

    def test_not_utf8(self, tmp_path: Path) -> None:
        """WP-1.4 AC3: binary content is refused with the file error."""
        path = tmp_path / "bin.txt"
        path.write_bytes(b"\xff\xfe\x00\x01")
        with pytest.raises(SolarSpectrumFileError, match="UTF-8"):
            load_solar_irradiance_text(path, GRID_1NM)

    def test_data_errors_propagate(self, tmp_path: Path) -> None:
        """WP-1.4 AC3: valid syntax with invalid data raises the data error."""
        path = tmp_path / "um.txt"
        path.write_text("0.29 1\n1.01 1\n", encoding="utf-8")
        with pytest.raises(InvalidSolarSpectrumError, match="micrometres"):
            load_solar_irradiance_text(path, GRID_1NM)
