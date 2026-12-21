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

**The spectrum is always at 1 AU.** Nothing in this module applies the Earth-Sun distance:
a :class:`SolarSpectrum` is the irradiance at 1 AU, and only the atmosphere backends scale it
by ``1 / d**2`` for the actual distance ``d`` (in AU) of a geometry. There is therefore no
way to apply the distance twice.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import constants

from orss.atmosphere._common import real_scalar, update_array, update_text
from orss.core import (
    Quantity,
    SpectralGrid,
    Spectrum,
    planck_spectral_radiance,
)
from orss.errors import (
    InvalidSolarSpectrumError,
    SolarSpectrumFileError,
    SolarSpectrumFileNotFoundError,
    SpectralError,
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
#: Largest text file :func:`load_solar_irradiance_text` reads, in bytes (a 2-column text
#: spectrum of a million rows is about 30 MB).
MAX_SOLAR_FILE_BYTES = 64 * 2**20
_MIN_FILE_ROWS = 2
_DIGEST_TAG = "orss.atmosphere.solar.v1"


def _positive_finite(name: str, value: object) -> float:
    return real_scalar(
        name,
        value,
        lo=0.0,
        hi=None,
        lo_inclusive=False,
        hi_inclusive=False,
        error=InvalidSolarSpectrumError,
    )


def _bin_edges(grid: SpectralGrid) -> NDArray[np.float64]:
    """Edges of the ``m`` full bins of ``grid``: midpoints between neighbouring points, and
    for the first and last point a bin that is symmetric about the point, using the adjacent
    step. Shape ``(m + 1,)``."""
    wl = grid.wavelength_nm
    edges = np.empty(wl.size + 1)
    edges[1:-1] = 0.5 * (wl[:-1] + wl[1:])
    edges[0] = wl[0] - 0.5 * (wl[1] - wl[0])
    edges[-1] = wl[-1] + 0.5 * (wl[-1] - wl[-2])
    return edges


@dataclass(frozen=True, slots=True)
class SolarSpectrum:
    """A solar spectral irradiance at 1 AU, with provenance.

    The spectrum is **always the irradiance at 1 AU**: the Earth-Sun distance is applied by
    the atmosphere backends, once, and nowhere else.

    Attributes:
        spectrum: irradiance, W m^-2 nm^-1, on a plane normal to the beam, at 1 AU; finite,
            one-dimensional and non-negative.
        label: provenance string, e.g. ``"synthetic Planck 5772 K, TSI 1361 W m-2"``;
            a non-empty string.
        is_synthetic: True for :func:`synthetic_solar_irradiance`; False for measured data.
            A ``bool``.

    Raises:
        InvalidSolarSpectrumError: ``spectrum`` is not an irradiance :class:`~orss.core.Spectrum`
            with finite, non-negative values on one axis; ``label`` is not a non-empty string;
            ``is_synthetic`` is not a bool.
    """

    spectrum: Spectrum
    label: str
    is_synthetic: bool

    def __post_init__(self) -> None:
        if not isinstance(self.spectrum, Spectrum):
            raise InvalidSolarSpectrumError(
                f"spectrum must be an orss.core.Spectrum, got {type(self.spectrum).__name__}"
            )
        if self.spectrum.quantity is not Quantity.IRRADIANCE:
            raise InvalidSolarSpectrumError(
                f"spectrum must have quantity irradiance, got {self.spectrum.quantity.value!r}"
            )
        values = self.spectrum.values
        if values.ndim != 1:
            raise InvalidSolarSpectrumError(f"spectrum must be 1-D, got shape {values.shape}")
        if not np.isfinite(values).all():
            raise InvalidSolarSpectrumError("spectrum must be finite (found NaN or infinity)")
        if (values < 0.0).any():
            raise InvalidSolarSpectrumError("spectrum must be >= 0")
        if not isinstance(self.label, str) or not self.label.strip():
            raise InvalidSolarSpectrumError(f"label must be a non-empty string, got {self.label!r}")
        if not isinstance(self.is_synthetic, bool):
            raise InvalidSolarSpectrumError(
                f"is_synthetic must be a bool, got {self.is_synthetic!r}"
            )

    def digest(self) -> str:
        """SHA-256 hex digest identifying this spectrum.

        Covers, in this order: the text ``"orss.atmosphere.solar.v1"``, the label, the
        wavelength grid, the values, and one byte for ``is_synthetic``. A text is its UTF-8
        byte length (u64 big-endian) then the bytes; an array is its number of axes and each
        extent (u64 big-endian) then little-endian float64 values (``-0.0`` as ``0.0``). It
        does not depend on ``PYTHONHASHSEED`` or the platform.
        """
        digest = hashlib.sha256()
        update_text(digest, _DIGEST_TAG)
        update_text(digest, self.label)
        update_array(digest, self.spectrum.grid.wavelength_nm)
        update_array(digest, self.spectrum.values)
        digest.update(b"\x01" if self.is_synthetic else b"\x00")
        return digest.hexdigest()

    def on_grid(self, grid: SpectralGrid) -> Spectrum:
        """The 1 AU irradiance on ``grid``, as a bin average of the source.

        **Definition.** Let ``S(lambda)`` be the piecewise-linear interpolant of the source
        samples. Point ``j`` of ``grid`` owns the bin ``[e_j, e_(j+1)]`` whose edges are the
        midpoints between it and its neighbours (for the first and last point the bin is
        symmetric about the point, using the adjacent step, so every bin is a *full* bin)::

            E_grid[j] = 1 / (e_(j+1) - e_j) * integral_{e_j}^{e_(j+1)} S(lambda) d lambda

        The integral is exact: it is summed trapezoid by trapezoid over the union of the
        source samples that lie inside the bin and the two bin edges (the interpolant is
        linear between consecutive union points). The value at a grid point therefore depends
        only on the source and on that point's own bin: not on the rest of the grid, so
        computing a contiguous chunk of a grid gives the same values as computing the whole
        grid (up to the rounding of the bin edges, and exactly when the chunk's end bins are
        the same bins).

        Where the source is finer than the grid, this is the average of the source over the
        bin (it conserves the integral, so a narrow line keeps its equivalent width). Where
        the source is much coarser than the grid, a bin lies inside one source interval, where
        ``S`` is linear, and the average equals the linearly interpolated value at the grid
        point. In between there is no switch: the result varies continuously with the source
        sampling. For a source step equal to the grid step the average is 3/4, 1/8, 1/8 of
        the point and its neighbours: a mild smoothing, not an identity.

        **One exception: a source that is already on ``grid``** (``grid == spectrum.grid``)
        is returned unchanged, because there is nothing to resample.

        Args:
            grid: target grid, nm.

        Returns:
            Irradiance, W m^-2 nm^-1, at 1 AU, on ``grid``.

        Raises:
            InvalidSolarSpectrumError: ``grid`` is not a SpectralGrid, or the source does not
                cover every bin of ``grid`` fully, which includes the half step beyond the
                first and last grid point; the message gives the wavelength range needed.
        """
        if not isinstance(grid, SpectralGrid):
            raise InvalidSolarSpectrumError(
                f"grid must be a SpectralGrid, got {type(grid).__name__}"
            )
        source = self.spectrum
        if source.grid == grid:
            return source
        x = source.grid.wavelength_nm
        edges = _bin_edges(grid)
        if x[0] > edges[0] or x[-1] < edges[-1]:
            raise InvalidSolarSpectrumError(
                f"the solar spectrum spans {float(x[0])!r}-{float(x[-1])!r} nm but the grid "
                f"needs {float(edges[0])!r}-{float(edges[-1])!r} nm (its span "
                f"{grid.start_nm!r}-{grid.stop_nm!r} nm plus half a step at each end, so that "
                "every bin is covered fully)"
            )
        inside = x[(x > edges[0]) & (x < edges[-1])]
        nodes = np.unique(np.concatenate((edges, inside)))
        at_nodes = np.interp(nodes, x, source.values)
        areas = 0.5 * (at_nodes[1:] + at_nodes[:-1]) * np.diff(nodes)
        starts = np.searchsorted(nodes, edges[:-1])
        values = np.add.reduceat(areas, starts) / np.diff(edges)
        return Spectrum(grid, values, Quantity.IRRADIANCE)

    def __reduce__(self) -> tuple[type[SolarSpectrum], tuple[Spectrum, str, bool]]:
        """Pickle through the constructor, so unpickling validates."""
        return (SolarSpectrum, (self.spectrum, self.label, self.is_synthetic))

    def __copy__(self) -> SolarSpectrum:
        return self

    def __deepcopy__(self, memo: dict[int, object]) -> SolarSpectrum:
        return self


def synthetic_solar_irradiance(
    grid: SpectralGrid,
    *,
    total_solar_irradiance_w_m2: float = 1361.0,
    temperature_k: float = 5772.0,
) -> SolarSpectrum:
    """A synthetic Planck-shaped solar irradiance at 1 AU (NOT a measured spectrum).

    Equation: the Stefan-Boltzmann law gives ``pi * integral_0^inf B(lambda, T) d lambda =
    sigma T^4``, so with ``TSI`` the total solar irradiance at 1 AU::

        E(lambda) = TSI * pi * B(lambda, T) / (sigma * T^4)      [W m^-2 nm^-1]

    The integral over *all* wavelengths equals ``TSI``; the integral over a grid's span is
    smaller by the blackbody fraction outside it (for 5772 K about 3 % lies beyond 2500 nm).
    The spectrum is at 1 AU; the backends apply the Earth-Sun distance. The default TSI
    1361 W m^-2 is the 2011 nominal-value convention (Kopp & Lean 2011); the 5772 K
    temperature is IAU 2015 Resolution B3 nominal effective solar temperature.

    Validity: a blackbody has no absorption lines and misses the ultraviolet deficit, so it
    differs from the measured spectrum by up to tens of percent at individual wavelengths.

    Args:
        grid: wavelength grid, nm. The spectrum is evaluated at its points.
        total_solar_irradiance_w_m2: total solar irradiance at 1 AU, W m^-2, finite, > 0.
        temperature_k: blackbody temperature, K, finite, > 0.

    Returns:
        :class:`SolarSpectrum` with ``is_synthetic=True`` and a label such as
        ``"synthetic Planck 5772 K, TSI 1361 W m-2"``.

    Raises:
        InvalidSolarSpectrumError: an argument is not a finite positive real number, ``grid``
            is not a SpectralGrid, or the result is not finite.
    """
    if not isinstance(grid, SpectralGrid):
        raise InvalidSolarSpectrumError(f"grid must be a SpectralGrid, got {type(grid).__name__}")
    tsi = _positive_finite("total_solar_irradiance_w_m2", total_solar_irradiance_w_m2)
    temp = _positive_finite("temperature_k", temperature_k)
    label = f"synthetic Planck {temp:g} K, TSI {tsi:g} W m-2"
    try:
        with np.errstate(all="ignore"):
            radiance = planck_spectral_radiance(grid.wavelength_nm, temp)
            values = tsi * np.pi * radiance / (_STEFAN_BOLTZMANN * temp**4)
        return SolarSpectrum(Spectrum(grid, values, Quantity.IRRADIANCE), label, True)
    except SpectralError as exc:
        raise InvalidSolarSpectrumError(f"could not form the Planck spectrum: {exc}") from exc


def _as_1d_finite(name: str, values: ArrayLike) -> NDArray[np.float64]:
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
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
    label: str,
) -> SolarSpectrum:
    """Bring a measured solar spectrum, given at 1 AU, onto ``grid``.

    The result is the irradiance **at 1 AU** on ``grid``; the Earth-Sun distance is applied by
    the backends, not here. The resampling is :meth:`SolarSpectrum.on_grid` (see its
    docstring for the exact definition): the bin average of the source's piecewise-linear
    interpolant over each full bin of ``grid``, which is the bin average where the source is
    finer than the grid and the interpolated value where it is coarser.

    Args:
        wavelength_nm: source wavelengths, nm, 1-D, finite, > 0, strictly increasing, with
            maximum >= 100 (smaller suggests micrometres).
        irradiance_w_m2_nm: source irradiance at 1 AU, W m^-2 nm^-1, finite, >= 0.
        grid: target grid; the source must cover every bin of it fully, that is the grid's
            span plus half a step at each end.
        label: provenance string (instrument, version, citation).

    Returns:
        :class:`SolarSpectrum` on ``grid`` with ``is_synthetic=False``.

    Raises:
        InvalidSolarSpectrumError: invalid arrays or arguments, or the source does not cover
            the bins of the grid.
    """
    if not isinstance(grid, SpectralGrid):
        raise InvalidSolarSpectrumError(f"grid must be a SpectralGrid, got {type(grid).__name__}")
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
    try:
        source = SolarSpectrum(Spectrum(SpectralGrid(wl), irr, Quantity.IRRADIANCE), label, False)
    except SpectralError as exc:
        raise InvalidSolarSpectrumError(f"wavelength_nm is not a valid axis: {exc}") from exc
    return SolarSpectrum(source.on_grid(grid), label, False)


def load_solar_irradiance_text(
    path: str | Path,
    grid: SpectralGrid,
    *,
    label: str | None = None,
) -> SolarSpectrum:
    """Read a two-column text spectrum and call :func:`solar_irradiance_from_arrays`.

    File format: UTF-8 (a leading byte-order mark is accepted), one sample per line,
    ``wavelength_nm`` then ``irradiance_w_m2_nm`` (at 1 AU) separated by whitespace and/or a
    comma; ``#`` starts a comment (whole line or trailing); blank lines are ignored. At most
    :data:`MAX_SOLAR_FILE_BYTES` are read from the opened file, and a file with more bytes is
    refused (the bound is on the read, not only on a prior size check).

    Args:
        path: file to read.
        grid: target grid.
        label: provenance label; defaults to ``"measured, <file name>"``.

    Raises:
        SolarSpectrumFileNotFoundError: the file does not exist or is not a regular file.
        SolarSpectrumFileError: file unreadable or too large, not UTF-8, a line that is not
            two finite numbers (the message names the 1-based line number), or fewer than 2
            data rows.
        InvalidSolarSpectrumError: ``path`` is not a path, or the data are invalid (see
            :func:`solar_irradiance_from_arrays`).
    """
    try:
        file = Path(path)
    except TypeError as exc:
        raise InvalidSolarSpectrumError(
            f"path must be a str or a path, got {type(path).__name__}"
        ) from exc
    if not file.is_file():
        raise SolarSpectrumFileNotFoundError(f"solar spectrum file not found: {file}")
    try:
        with file.open("rb") as handle:
            raw = handle.read(MAX_SOLAR_FILE_BYTES + 1)
    except OSError as exc:
        raise SolarSpectrumFileError(f"cannot read {file}: {exc}") from exc
    if len(raw) > MAX_SOLAR_FILE_BYTES:
        raise SolarSpectrumFileError(
            f"{file} is larger than the limit of {MAX_SOLAR_FILE_BYTES} bytes"
        )
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise SolarSpectrumFileError(f"{file} is not UTF-8 text: {exc}") from exc
    wavelengths: list[float] = []
    irradiances: list[float] = []
    for number, line_text in enumerate(text.splitlines(), start=1):
        line = line_text.split("#", 1)[0].replace(",", " ").split()
        if not line:
            continue
        pair = _parse_pair(line)
        if pair is None:
            raise SolarSpectrumFileError(
                f"{file}, line {number}: expected two finite numbers "
                f"(wavelength_nm, irradiance_w_m2_nm), got {line_text.strip()!r}"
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
