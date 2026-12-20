"""Extraterrestrial solar spectral irradiance on a :class:`~orss.core.SpectralGrid`.

Two sources are supported:

* :func:`synthetic_solar_irradiance`: a **synthetic** Planck-shaped spectrum scaled to a stated
  total solar irradiance. It has no Fraunhofer lines and is *not* a measurement; use it for
  tests, previews and closed-form validation cases.
* :func:`solar_irradiance_from_arrays` and :func:`load_solar_irradiance_text`: a measured
  spectrum supplied by the user (given at 1 AU). ORSS bundles no measured solar spectrum.

All functions return a :class:`SolarSpectrum`, which carries the irradiance as a
:class:`~orss.core.Spectrum` (W m^-2 nm^-1, on a plane normal to the beam) together with a
provenance ``label``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import constants

from orss.core import (
    Quantity,
    SpectralGrid,
    Spectrum,
    interpolate,
    planck_spectral_radiance,
    rebin,
)
from orss.errors import (
    InvalidGridError,
    InvalidSolarSpectrumError,
    SolarSpectrumFileError,
    SolarSpectrumFileNotFoundError,
)

__all__ = [
    "MAX_SOLAR_FILE_BYTES",
    "SolarSpectrum",
    "load_solar_irradiance_text",
    "solar_irradiance_from_arrays",
    "synthetic_solar_irradiance",
]

_STEFAN_BOLTZMANN = constants.Stefan_Boltzmann  # W m^-2 K^-4
# A measured axis whose maximum is below this many nm is almost certainly in micrometres
# (the whole solar spectrum spans 0.2-2.5 um), not nm.
_MIN_PLAUSIBLE_MAX_WAVELENGTH_NM = 100.0
# Rebin (bin average) rather than interpolate when the source spacing is at most this
# fraction of the target spacing.
_REBIN_SPACING_RATIO = 0.25
#: Largest text file :func:`load_solar_irradiance_text` reads, in bytes (a 2-column text
#: spectrum of a million rows is about 30 MB).
MAX_SOLAR_FILE_BYTES = 64 * 2**20
_MIN_FILE_ROWS = 2


@dataclass(frozen=True, slots=True)
class SolarSpectrum:
    """A solar spectral irradiance with provenance.

    Attributes:
        spectrum: irradiance, W m^-2 nm^-1, on a plane normal to the beam, at the Earth-Sun
            distance that was requested when it was built.
        label: provenance string, e.g. ``"synthetic Planck 5772 K, TSI 1361 W m-2"``.
        is_synthetic: True for :func:`synthetic_solar_irradiance`; False for measured data.
    """

    spectrum: Spectrum
    label: str
    is_synthetic: bool


def _positive_finite(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float | np.floating | np.integer):
        raise InvalidSolarSpectrumError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise InvalidSolarSpectrumError(f"{name} must be finite and > 0, got {number!r}")
    return number


def synthetic_solar_irradiance(
    grid: SpectralGrid,
    *,
    total_solar_irradiance_w_m2: float = 1361.0,
    temperature_k: float = 5772.0,
    earth_sun_distance_au: float = 1.0,
) -> SolarSpectrum:
    """A synthetic Planck-shaped solar irradiance (NOT a measured spectrum).

    Equation: the Stefan-Boltzmann law gives ``pi * integral_0^inf B(lambda, T) d lambda =
    sigma T^4``, so with ``TSI`` the total solar irradiance at 1 AU and ``d`` the
    Earth-Sun distance in AU::

        E(lambda) = TSI * pi * B(lambda, T) / (sigma * T^4) / d^2      [W m^-2 nm^-1]

    The integral over *all* wavelengths equals ``TSI / d^2``; the integral over a grid's span
    is smaller by the blackbody fraction outside it (for 5772 K about 3 % lies beyond
    2500 nm). The default TSI 1361 W m^-2 is the 2011 nominal-value
    convention (Kopp & Lean 2011); the 5772 K temperature is IAU 2015 Resolution B3 nominal
    effective solar temperature.

    Validity: a blackbody has no absorption lines and misses the ultraviolet deficit, so it
    differs from the measured spectrum by up to tens of percent at individual wavelengths.

    Args:
        grid: wavelength grid, nm.
        total_solar_irradiance_w_m2: total solar irradiance at 1 AU, W m^-2, finite, > 0.
        temperature_k: blackbody temperature, K, finite, > 0.
        earth_sun_distance_au: Earth-Sun distance, AU, finite, > 0.

    Returns:
        :class:`SolarSpectrum` with ``is_synthetic=True`` and a label such as
        ``"synthetic Planck 5772 K, TSI 1361 W m-2"``.

    Raises:
        InvalidSolarSpectrumError: an argument is not a finite positive real number.
    """
    tsi = _positive_finite("total_solar_irradiance_w_m2", total_solar_irradiance_w_m2)
    temp = _positive_finite("temperature_k", temperature_k)
    dist = _positive_finite("earth_sun_distance_au", earth_sun_distance_au)
    radiance = planck_spectral_radiance(grid.wavelength_nm, temp)
    values = tsi * np.pi * radiance / (_STEFAN_BOLTZMANN * temp**4) / dist**2
    label = f"synthetic Planck {temp:g} K, TSI {tsi:g} W m-2"
    if dist != 1.0:
        label += f", at {dist:g} AU"
    return SolarSpectrum(Spectrum(grid, values, Quantity.IRRADIANCE), label, True)


def _to_grid(source: Spectrum, grid: SpectralGrid) -> Spectrum:
    """Bring an irradiance spectral density onto ``grid``.

    Rule: if the source's median spacing is at most a quarter of the target's median
    spacing, the target bins contain many source samples and the bin average
    (:func:`~orss.core.rebin`) conserves the integral; otherwise the source is similar to or
    coarser than the target and :func:`~orss.core.interpolate` gives point values.
    """
    source_step = float(np.median(np.diff(source.grid.wavelength_nm)))
    target_step = float(np.median(np.diff(grid.wavelength_nm)))
    if source_step <= _REBIN_SPACING_RATIO * target_step:
        return rebin(source, grid)
    return interpolate(source, grid)


def _as_1d_finite(name: str, values: ArrayLike) -> NDArray[np.float64]:
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise InvalidSolarSpectrumError(f"{name} must be an array of real numbers: {exc}") from exc
    if array.ndim != 1:
        raise InvalidSolarSpectrumError(f"{name} must be 1-D, got shape {array.shape}")
    if not np.isfinite(array).all():
        raise InvalidSolarSpectrumError(f"{name} must be finite (found NaN or infinity)")
    return array


def solar_irradiance_from_arrays(
    wavelength_nm: ArrayLike,
    irradiance_w_m2_nm: ArrayLike,
    grid: SpectralGrid,
    *,
    earth_sun_distance_au: float = 1.0,
    label: str,
) -> SolarSpectrum:
    """Bring a measured solar spectrum, given at 1 AU, onto ``grid``.

    Equation: ``E_grid(lambda) = resample(E_1AU)(lambda) / d^2`` with ``d`` the Earth-Sun
    distance in AU (inverse-square law for a point-like source). The resampling rule: the
    source is a spectral density, so when its median spacing is at most a quarter of the
    grid's median spacing it is bin-averaged with :func:`orss.core.rebin` (conserves the
    integral over each grid bin); otherwise it is linearly interpolated with
    :func:`orss.core.interpolate`.

    Args:
        wavelength_nm: source wavelengths, nm, 1-D, finite, > 0, strictly increasing, with
            maximum >= 100 (smaller suggests micrometres).
        irradiance_w_m2_nm: source irradiance at 1 AU, W m^-2 nm^-1, finite, >= 0.
        grid: target grid; must lie within ``[wavelength_nm[0], wavelength_nm[-1]]``.
        earth_sun_distance_au: Earth-Sun distance, AU, finite, > 0.
        label: provenance string (instrument, version, citation).

    Returns:
        :class:`SolarSpectrum` with ``is_synthetic=False``.

    Raises:
        InvalidSolarSpectrumError: invalid arrays or arguments, or the source does not cover
            the grid.
    """
    dist = _positive_finite("earth_sun_distance_au", earth_sun_distance_au)
    if not isinstance(label, str) or not label.strip():
        raise InvalidSolarSpectrumError("label must be a non-empty string")
    wl = _as_1d_finite("wavelength_nm", wavelength_nm)
    irr = _as_1d_finite("irradiance_w_m2_nm", irradiance_w_m2_nm)
    if wl.size != irr.size:
        raise InvalidSolarSpectrumError(
            f"wavelength_nm and irradiance_w_m2_nm must have the same length, "
            f"got {wl.size} and {irr.size}"
        )
    if wl.size < _MIN_FILE_ROWS:
        raise InvalidSolarSpectrumError(f"need at least 2 samples, got {wl.size}")
    if float(wl.max()) < _MIN_PLAUSIBLE_MAX_WAVELENGTH_NM:
        raise InvalidSolarSpectrumError(
            f"the largest wavelength is {float(wl.max())!r}, below "
            f"{_MIN_PLAUSIBLE_MAX_WAVELENGTH_NM:g} nm: the values may be micrometres; "
            "convert to nm (multiply by 1000) and the irradiance to per nm"
        )
    if not (wl > 0.0).all():
        raise InvalidSolarSpectrumError("wavelength_nm must be > 0")
    steps = np.diff(wl)
    if not (steps > 0.0).all():
        bad = int(np.argmax(steps <= 0.0))
        raise InvalidSolarSpectrumError(
            f"wavelength_nm must be strictly increasing; wavelength_nm[{bad}] = "
            f"{float(wl[bad])!r} is followed by {float(wl[bad + 1])!r}"
        )
    if not (irr >= 0.0).all():
        bad = int(np.argmax(irr < 0.0))
        raise InvalidSolarSpectrumError(
            f"irradiance_w_m2_nm must be >= 0; irradiance_w_m2_nm[{bad}] = {float(irr[bad])!r}"
        )
    if wl[0] > grid.start_nm or wl[-1] < grid.stop_nm:
        raise InvalidSolarSpectrumError(
            f"the source spectrum spans {float(wl[0])!r}-{float(wl[-1])!r} nm but the grid "
            f"spans {grid.start_nm!r}-{grid.stop_nm!r} nm; the source must cover the grid"
        )
    try:
        source = Spectrum(SpectralGrid(wl), irr, Quantity.IRRADIANCE)
    except InvalidGridError as exc:
        raise InvalidSolarSpectrumError(f"wavelength_nm is not a valid axis: {exc}") from exc
    resampled = _to_grid(source, grid)
    return SolarSpectrum(resampled / dist**2, label, False)


def load_solar_irradiance_text(
    path: str | Path,
    grid: SpectralGrid,
    *,
    earth_sun_distance_au: float = 1.0,
    label: str | None = None,
) -> SolarSpectrum:
    """Read a two-column text spectrum and call :func:`solar_irradiance_from_arrays`.

    File format: one sample per line, ``wavelength_nm`` then ``irradiance_w_m2_nm`` (at 1 AU)
    separated by whitespace and/or a comma; ``#`` starts a comment (whole line or trailing);
    blank lines are ignored. Files above :data:`MAX_SOLAR_FILE_BYTES` are refused.

    Args:
        path: file to read.
        grid: target grid.
        earth_sun_distance_au: Earth-Sun distance, AU, > 0.
        label: provenance label; defaults to ``"measured, <file name>"``.

    Raises:
        SolarSpectrumFileNotFoundError: the file does not exist or is not a regular file.
        SolarSpectrumFileError: file too large, a line that is not two finite numbers (the
            message names the 1-based line number), or fewer than 2 data rows.
        InvalidSolarSpectrumError: the data are invalid (see
            :func:`solar_irradiance_from_arrays`).
    """
    file = Path(path)
    if not file.is_file():
        raise SolarSpectrumFileNotFoundError(f"solar spectrum file not found: {file}")
    size = file.stat().st_size
    if size > MAX_SOLAR_FILE_BYTES:
        raise SolarSpectrumFileError(
            f"{file} is {size} bytes; the limit is {MAX_SOLAR_FILE_BYTES} bytes"
        )
    try:
        text = file.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise SolarSpectrumFileError(f"{file} is not UTF-8 text: {exc}") from exc
    wavelengths: list[float] = []
    irradiances: list[float] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].replace(",", " ").split()
        if not line:
            continue
        pair = _parse_pair(line)
        if pair is None:
            raise SolarSpectrumFileError(
                f"{file}, line {number}: expected two finite numbers "
                f"(wavelength_nm, irradiance_w_m2_nm), got {raw.strip()!r}"
            )
        wavelengths.append(pair[0])
        irradiances.append(pair[1])
    if len(wavelengths) < _MIN_FILE_ROWS:
        raise SolarSpectrumFileError(
            f"{file} has {len(wavelengths)} data rows; at least {_MIN_FILE_ROWS} are needed"
        )
    return solar_irradiance_from_arrays(
        wavelengths,
        irradiances,
        grid,
        earth_sun_distance_au=earth_sun_distance_au,
        label=label if label is not None else f"measured, {file.name}",
    )


def _parse_pair(tokens: list[str]) -> tuple[float, float] | None:
    if len(tokens) != 2 or any("_" in t for t in tokens):
        return None
    try:
        first, second = float(tokens[0]), float(tokens[1])
    except ValueError:
        return None
    if not (math.isfinite(first) and math.isfinite(second)):
        return None
    return first, second
