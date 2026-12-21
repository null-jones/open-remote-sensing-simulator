"""Extraterrestrial solar spectral irradiance at 1 AU, resampled onto any run grid.

Two kinds of source are supported, and neither is tied to a grid:

* :func:`synthetic_solar_irradiance`: a **synthetic** Planck-shaped spectrum scaled to a stated
  total solar irradiance. It is *analytic*: defined at every wavelength, with no Fraunhofer
  lines. It is not a measurement; use it for tests, previews and closed-form validation cases.
* :func:`solar_irradiance_from_arrays` and :func:`load_solar_irradiance_text`: a **tabulated**
  measured spectrum supplied by the user (given at 1 AU) that keeps its own samples. ORSS
  bundles no measured solar spectrum.

A :class:`SolarSpectrum` is brought onto a run grid with :meth:`SolarSpectrum.on_grid`, which
always returns the mean of the spectrum over each grid point's full bin. The value at a grid
point depends only on the source and on that bin, never on the rest of the grid, so computing a
chunk of a grid gives the same values as computing the whole grid.

**The spectrum is always at 1 AU.** Nothing in this module applies the Earth-Sun distance:
a :class:`SolarSpectrum` is the irradiance at 1 AU, and only the atmosphere backends scale it
by ``1 / d**2`` for the actual distance ``d`` (in AU) of a geometry. There is therefore no
way to apply the distance twice.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import constants, special

from orss.atmosphere._common import (
    pack_floats,
    real_scalar,
    refuse_state_restore,
    require_exact_type,
    require_text,
    update_array,
    update_text,
)
from orss.core import Quantity, SpectralGrid, Spectrum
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

# hc/k in nm K: the Planck exponent is x = _HC_OVER_K_NM_K / (lambda_nm * T_K).
_HC_OVER_K_NM_K = constants.h * constants.c / constants.k * 1e9
_PLANCK_FRACTION_FACTOR = 15.0 / math.pi**4  # E_mean = TSI * 15/pi^4 * dG / width_nm
_PI4_OVER_15 = math.pi**4 / 15.0
_SERIES_SWITCH = 2.0  # t below this: Bernoulli series; above: exponential series
_BERNOULLI_TERMS = 100  # |t / 2 pi| <= 0.32 at the switch: 0.32**100 is far below 1e-16
_EXP_TERMS = 40  # exp(-2 * 40) ~ 1e-35 at the switch
_WIEN_CUTOFF = 800.0  # t**3 * exp(-t) underflows beyond this
# A measured axis whose maximum is below this many nm is almost certainly in micrometres
# (the whole solar spectrum spans 0.2-2.5 um), not nm.
_MIN_PLAUSIBLE_MAX_WAVELENGTH_NM = 100.0
#: Largest text file :func:`load_solar_irradiance_text` reads, in bytes (a 2-column text
#: spectrum of a million rows is about 30 MB).
MAX_SOLAR_FILE_BYTES = 64 * 2**20
_MIN_FILE_ROWS = 2
_DIGEST_TAG = "orss.atmosphere.solar.v1"
_PLANCK_DIGEST_TAG = "orss.atmosphere.solar.planck.v1"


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


@cache
def _bernoulli_coefficients() -> NDArray[np.float64]:
    """``c_k = B_k / k!`` for k = 0 .. _BERNOULLI_TERMS - 1, with ``B_1 = -1/2``.

    For even ``k >= 2``: ``B_k / k! = (-1)**(k/2 + 1) * 2 * zeta(k) / (2 pi)**k``.
    """
    c = np.zeros(_BERNOULLI_TERMS)
    c[0] = 1.0
    c[1] = -0.5
    k = np.arange(2, _BERNOULLI_TERMS, 2)
    c[2::2] = (-1.0) ** (k // 2 + 1) * 2.0 * special.zeta(k) / (2.0 * math.pi) ** k
    return c


def _planck_head(t: NDArray[np.float64]) -> NDArray[np.float64]:
    """``H(t) = integral_0^t s^3 / (exp(s) - 1) ds`` for ``0 < t <= 2``.

    Series ``s / (exp(s) - 1) = sum_k B_k s^k / k!`` integrated term by term:
    ``H(t) = sum_k (B_k / k!) t^(k+3) / (k+3)``; it converges for ``t < 2 pi``.
    """
    c = _bernoulli_coefficients()
    k = np.arange(c.size)
    terms = c / (k + 3.0)
    result = np.asarray(
        np.polynomial.polynomial.polyval(t, np.concatenate(([0.0] * 3, terms))), dtype=np.float64
    )
    return result


def _planck_tail(t: NDArray[np.float64]) -> NDArray[np.float64]:
    """``G(t) = integral_t^inf s^3 / (exp(s) - 1) ds`` for ``t >= 2``.

    ``1 / (exp(s) - 1) = sum_(n>=1) exp(-n s)`` integrated term by term:
    ``G(t) = sum_n exp(-n t) (t^3 / n + 3 t^2 / n^2 + 6 t / n^3 + 6 / n^4)``.
    Zero beyond ``t = 800`` (the value is below 1e-300 there).
    """
    result = np.zeros_like(t)
    live = t <= _WIEN_CUTOFF
    tl = t[live]
    total = np.zeros_like(tl)
    for n in range(1, _EXP_TERMS + 1):
        total += np.exp(-n * tl) * (tl**3 / n + 3.0 * tl**2 / n**2 + 6.0 * tl / n**3 + 6.0 / n**4)
    result[live] = total
    return result


def _planck_bin_integral(
    t_hi: NDArray[np.float64], t_lo: NDArray[np.float64]
) -> NDArray[np.float64]:
    """``G(t_lo) - G(t_hi)`` = ``integral_{t_lo}^{t_hi} s^3 / (exp(s) - 1) ds`` for
    ``t_hi > t_lo > 0``, without subtracting two near-equal large numbers: both ends beyond
    the switch use the tail series, both below it the head series, a bin that straddles it
    uses ``pi^4/15`` for the head."""
    out = np.empty_like(t_hi)
    both_low = t_hi <= _SERIES_SWITCH
    both_high = t_lo >= _SERIES_SWITCH
    mixed = ~(both_low | both_high)
    if both_low.any():
        out[both_low] = _planck_head(t_hi[both_low]) - _planck_head(t_lo[both_low])
    if both_high.any():
        out[both_high] = _planck_tail(t_lo[both_high]) - _planck_tail(t_hi[both_high])
    if mixed.any():
        out[mixed] = _PI4_OVER_15 - _planck_tail(t_hi[mixed]) - _planck_head(t_lo[mixed])
    return out


def _rebuild_solar(kwargs: dict[str, object]) -> SolarSpectrum:
    try:
        return SolarSpectrum(**kwargs)  # type: ignore[arg-type]
    except TypeError as exc:
        raise InvalidSolarSpectrumError(f"cannot rebuild a SolarSpectrum: {exc}") from exc


@dataclass(frozen=True, slots=True)
class SolarSpectrum:
    """A solar spectral irradiance at 1 AU, with provenance: tabulated or analytic.

    The spectrum is **always the irradiance at 1 AU**: the Earth-Sun distance is applied by
    the backends, once, and nowhere else. It is not tied to any grid; :meth:`on_grid` gives
    its mean over each bin of a run grid.

    There are two kinds, told apart by :attr:`spectrum`:

    * **Tabulated** (``spectrum`` is a :class:`~orss.core.Spectrum`; built by
      :func:`solar_irradiance_from_arrays` and :func:`load_solar_irradiance_text`): the
      samples are the spectrum, interpolated linearly. It is defined only between its first
      and last sample.
    * **Analytic Planck** (``spectrum`` is ``None``; built by
      :func:`synthetic_solar_irradiance`): defined at every wavelength by
      ``planck_temperature_k`` and ``planck_total_solar_irradiance_w_m2``. It is always
      ``is_synthetic=True``, and it is biased over broad bands: against published Landsat 7
      ETM+ band solar irradiances the default (5772 K, 1361 W m^-2) differs by -10 % at
      450-515 nm, -7 % at 525-605, -2 % at 630-690, +1 % at 775-900, -16 % at 1550-1750 and
      -11 % at 2090-2350 nm (box means over those limits).

    Attributes:
        spectrum: tabulated irradiance, W m^-2 nm^-1, on a plane normal to the beam, at 1 AU;
            finite, one-dimensional and non-negative; or ``None`` for an analytic spectrum.
        label: provenance string, e.g. ``"synthetic Planck 5772 K, TSI 1361 W m-2"``; a
            non-empty string that encodes as UTF-8 (no lone surrogate).
        is_synthetic: True for :func:`synthetic_solar_irradiance`; False for measured data.
            A ``bool`` (provenance only).
        planck_temperature_k: blackbody temperature, K, > 0 (analytic only, else ``None``).
        planck_total_solar_irradiance_w_m2: total solar irradiance, W m^-2, > 0 (analytic only,
            else ``None``).

    Pickling goes through the constructor (so it validates); a pickle that restores state
    directly, and an instance of a subclass, are refused with
    :class:`~orss.errors.PickleRefusedError`.

    Raises:
        InvalidSolarSpectrumError: ``spectrum`` is neither ``None`` nor an irradiance
            :class:`~orss.core.Spectrum` with finite, non-negative values on one axis;
            an analytic spectrum has ``is_synthetic`` False;
            ``label`` is not a non-empty UTF-8 string; ``is_synthetic`` is not a bool; the
            Planck parameters are missing for an analytic spectrum or given with a tabulated
            one.
    """

    spectrum: Spectrum | None
    label: str
    is_synthetic: bool
    planck_temperature_k: float | None = field(default=None, kw_only=True)
    planck_total_solar_irradiance_w_m2: float | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        require_text("label", self.label, error=InvalidSolarSpectrumError)
        if not isinstance(self.is_synthetic, bool):
            raise InvalidSolarSpectrumError(
                f"is_synthetic must be a bool, got {self.is_synthetic!r}"
            )
        if self.spectrum is None:
            if not self.is_synthetic:
                raise InvalidSolarSpectrumError(
                    "an analytic Planck spectrum (spectrum=None) is not a measurement: "
                    "is_synthetic must be True"
                )
            temperature = _positive_finite("planck_temperature_k", self.planck_temperature_k)
            tsi = _positive_finite(
                "planck_total_solar_irradiance_w_m2", self.planck_total_solar_irradiance_w_m2
            )
            object.__setattr__(self, "planck_temperature_k", temperature)
            object.__setattr__(self, "planck_total_solar_irradiance_w_m2", tsi)
            return
        if (
            self.planck_temperature_k is not None
            or self.planck_total_solar_irradiance_w_m2 is not None
        ):
            raise InvalidSolarSpectrumError(
                "planck_temperature_k and planck_total_solar_irradiance_w_m2 belong to an "
                "analytic spectrum (spectrum=None); a tabulated spectrum has none"
            )
        if not isinstance(self.spectrum, Spectrum):
            raise InvalidSolarSpectrumError(
                f"spectrum must be an orss.core.Spectrum or None, got "
                f"{type(self.spectrum).__name__}"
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

    def _planck_parameters(self) -> tuple[float, float]:
        if self.planck_temperature_k is None or self.planck_total_solar_irradiance_w_m2 is None:
            raise InvalidSolarSpectrumError("this is not an analytic Planck spectrum")
        return self.planck_temperature_k, self.planck_total_solar_irradiance_w_m2

    @property
    def is_analytic(self) -> bool:
        """True for an analytic Planck spectrum (defined at every wavelength)."""
        return self.spectrum is None

    def digest(self) -> str:
        """SHA-256 hex digest identifying this spectrum.

        Tabulated: the text ``"orss.atmosphere.solar.v1"``, the label, the wavelength axis,
        the values, and one byte for ``is_synthetic``. Analytic: the text
        ``"orss.atmosphere.solar.planck.v1"``, the label, the temperature and the total
        solar irradiance (little-endian float64), and one byte for ``is_synthetic``; it
        depends on the parameters only, so it is stable for identical parameters. A text is
        its UTF-8 byte length (u64 big-endian) then the bytes; an array is its number of axes
        and each extent (u64 big-endian) then little-endian float64 values (``-0.0`` as
        ``0.0``). It does not depend on ``PYTHONHASHSEED`` or the platform.
        """
        digest = hashlib.sha256()
        if self.spectrum is None:
            temperature_k, tsi_w_m2 = self._planck_parameters()
            update_text(digest, _PLANCK_DIGEST_TAG)
            update_text(digest, self.label)
            digest.update(pack_floats(temperature_k, tsi_w_m2))
        else:
            update_text(digest, _DIGEST_TAG)
            update_text(digest, self.label)
            update_array(digest, self.spectrum.grid.wavelength_nm)
            update_array(digest, self.spectrum.values)
        digest.update(b"\x01" if self.is_synthetic else b"\x00")
        return digest.hexdigest()

    def on_grid(self, grid: SpectralGrid) -> Spectrum:
        """The 1 AU irradiance on ``grid``: the mean of the source over each point's full bin.

        **Definition.** Point ``j`` of ``grid`` owns the bin ``[e_j, e_(j+1)]`` whose edges are
        the midpoints between it and its neighbours (for the first and last point the bin is
        symmetric about the point, using the adjacent step, so every bin is a *full* bin)::

            E_grid[j] = 1 / (e_(j+1) - e_j) * integral_{e_j}^{e_(j+1)} S(lambda) d lambda

        ``S`` is the source spectrum. There is **no exception** for a source whose samples
        happen to lie on ``grid``: the value at a grid point depends only on the source and on
        that point's own bin, so computing any contiguous chunk of a grid gives the same
        values as computing the whole grid (for a uniform grid, to the rounding of the bin
        edges: a relative difference of order ``2e-15 * lambda / width``, about 1e-12 for a 1 nm
        bin at 500 nm; on a non-uniform grid the first and last point of a chunk
        have a symmetric bin about the point, which is a different bin than in the whole grid).

        **Analytic Planck source.** ``S`` is the Planck spectrum scaled to the total solar
        irradiance, ``S(lambda) = TSI * pi * B(lambda, T) / (sigma T^4)``. Substituting
        ``t = h c / (lambda k T)`` and using ``sigma = 2 pi^5 k^4 / (15 h^3 c^2)`` gives the
        closed form::

            E_grid[j] = TSI * 15 / pi^4 * (G(t_lo) - G(t_hi)) / (e_(j+1) - e_j)
            G(t)      = integral_t^inf s^3 / (exp(s) - 1) ds,    t_lo = hc/(k T e_(j+1)),
                                                                 t_hi = hc/(k T e_j)

        ``G`` is evaluated by two convergent series: for ``t >= 2`` the exponential series
        ``sum_n exp(-n t) (t^3/n + 3 t^2/n^2 + 6 t/n^3 + 6/n^4)`` (40 terms; the truncation is
        below 1e-34 relative); for ``t < 2`` the Bernoulli series
        ``pi^4/15 - sum_k (B_k/k!) t^(k+3)/(k+3)`` (100 terms; ratio 0.32 per term at the
        switch). The result is exact to rounding, with a
        relative error of about ``2e-15 * lambda / width`` (the two ends of a narrow bin are
        subtracted): 1e-13 for a 10 nm bin at 1000 nm, 1e-12 for 1 nm, 2e-9 for a 0.001 nm bin
        at 11000 nm. It is checked against ``scipy.integrate.quad`` in the
        tests. It needs no samples, so any grid is covered.

        **Tabulated source.** ``S`` is the piecewise-linear interpolant of the samples. The
        integral is exact: it is summed trapezoid by trapezoid over the union of the samples
        inside the bin and the two bin edges (the interpolant is linear between consecutive
        union points). A bin that is not fully inside the source's span is refused. Where the
        source is finer than the grid this is the bin average (it conserves the integral, so a
        narrow line keeps its equivalent width). Where the source is coarser than the grid a
        bin lies inside one source interval and the average is the linearly interpolated value.

        **Resolution of a tabulated spectrum.** Supply it at a resolution finer than any run
        grid and covering half a step beyond the grid at each end. A coarse source introduces
        two errors: the interpolant misses structure between samples (a line narrower than the
        source step can vanish entirely, an error of its whole equivalent width), and linear
        interpolation of a smooth spectrum with curvature ``f''`` is off by up to
        ``h^2 |f''| / 8`` for source step ``h`` (for the solar continuum at 5 nm steps in the
        visible about 0.02 %). At a source step equal to the grid step the result is 0.75,
        0.125, 0.125 of the point and its neighbours: with Fraunhofer lines this smoothing costs
        up to about 10 to 20 % in the strongest line cores and 1 to 4 % RMS (1 and 5 nm steps,
        380-450 nm, a surrogate line spectrum).

        **Grid choice.** The assembly grid must be several times finer than the narrowest
        response function that will be applied to it. A line-resolving backend must multiply
        the solar spectrum by the gas transmittance at its own resolution before averaging,
        not multiply two ``on_grid`` results.

        Args:
            grid: target grid, nm.

        Returns:
            Irradiance, W m^-2 nm^-1, at 1 AU, on ``grid``.

        Raises:
            InvalidSolarSpectrumError: ``grid`` is not a SpectralGrid; a tabulated source does
                not cover every bin of ``grid`` fully (the half step beyond the first and last
                grid point included; the message gives the wavelength range needed); an
                analytic source has a bin edge at or below 0 nm; or the result is not finite.
        """
        if not isinstance(grid, SpectralGrid):
            raise InvalidSolarSpectrumError(
                f"grid must be a SpectralGrid, got {type(grid).__name__}"
            )
        edges = _bin_edges(grid)
        if self.spectrum is None:
            return self._planck_on_grid(grid, edges)
        source = self.spectrum
        x = source.grid.wavelength_nm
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

    def _planck_on_grid(self, grid: SpectralGrid, edges: NDArray[np.float64]) -> Spectrum:
        temperature_k, tsi_w_m2 = self._planck_parameters()
        if edges[0] <= 0.0:
            raise InvalidSolarSpectrumError(
                f"the first bin of the grid starts at {float(edges[0])!r} nm (half a step "
                f"below {grid.start_nm!r} nm); the Planck spectrum needs bins above 0 nm"
            )
        with np.errstate(all="ignore"):
            t = _HC_OVER_K_NM_K / (edges * temperature_k)  # decreasing with edges
            integral = _planck_bin_integral(t[:-1], t[1:])
            values = tsi_w_m2 * _PLANCK_FRACTION_FACTOR * np.maximum(integral, 0.0) / np.diff(edges)
        if not np.isfinite(values).all():
            raise InvalidSolarSpectrumError(
                "the Planck bin means are not finite: the parameters are out of range"
            )
        return Spectrum(grid, values, Quantity.IRRADIANCE)

    def __reduce__(self) -> tuple[object, tuple[dict[str, object]]]:
        """Pickle through the constructor, so unpickling validates."""
        require_exact_type(self, SolarSpectrum)
        return (
            _rebuild_solar,
            (
                {
                    "spectrum": self.spectrum,
                    "label": self.label,
                    "is_synthetic": self.is_synthetic,
                    "planck_temperature_k": self.planck_temperature_k,
                    "planck_total_solar_irradiance_w_m2": self.planck_total_solar_irradiance_w_m2,
                },
            ),
        )

    def __setstate__(self, state: object) -> None:
        raise refuse_state_restore("SolarSpectrum")

    def __copy__(self) -> SolarSpectrum:
        return self

    def __deepcopy__(self, memo: dict[int, object]) -> SolarSpectrum:
        return self


def synthetic_solar_irradiance(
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

    **The spectrum is analytic and has no grid.** It is defined at every wavelength;
    :meth:`SolarSpectrum.on_grid` gives the exact mean over each bin of any grid (closed form,
    see there). The function no longer takes a grid (it took one up to WP-1.4g).

    Validity: a blackbody has no absorption lines and misses the ultraviolet deficit, so it
    differs from the measured spectrum by up to tens of percent at individual wavelengths.

    Args:
        total_solar_irradiance_w_m2: total solar irradiance at 1 AU, W m^-2, finite, > 0.
        temperature_k: blackbody temperature, K, finite, > 0.

    Returns:
        :class:`SolarSpectrum` with ``is_synthetic=True`` and a label such as
        ``"synthetic Planck 5772 K, TSI 1361 W m-2"``.

    Raises:
        InvalidSolarSpectrumError: an argument is not a finite positive real number.
    """
    tsi = _positive_finite("total_solar_irradiance_w_m2", total_solar_irradiance_w_m2)
    temp = _positive_finite("temperature_k", temperature_k)
    label = f"synthetic Planck {temp:g} K, TSI {tsi:g} W m-2"
    return SolarSpectrum(
        None,
        label,
        True,
        planck_temperature_k=temp,
        planck_total_solar_irradiance_w_m2=tsi,
    )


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
    *,
    label: str,
) -> SolarSpectrum:
    """A tabulated measured solar spectrum, given at 1 AU, keeping its own samples.

    The result is the irradiance **at 1 AU**; the Earth-Sun distance is applied by the
    backends, not here. It is not resampled here and is tied to no grid: a run grid takes the
    mean of its piecewise-linear interpolant over each full bin through
    :meth:`SolarSpectrum.on_grid` (see its docstring for the definition and for the error a
    coarse source introduces). **Supply the spectrum at a resolution finer than any run grid
    and covering half a step beyond the grid at each end**; a bin that is not covered fully is
    refused, and a source coarser than the grid is only linearly interpolated.

    Args:
        wavelength_nm: source wavelengths, nm, 1-D, finite, > 0, strictly increasing, with
            maximum >= 100 (smaller suggests micrometres).
        irradiance_w_m2_nm: source irradiance at 1 AU, W m^-2 nm^-1, finite, >= 0.
        label: provenance string (instrument, version, citation), non-empty UTF-8 text.

    Returns:
        A tabulated :class:`SolarSpectrum` with ``is_synthetic=False``.

    Raises:
        InvalidSolarSpectrumError: invalid arrays or arguments.
    """
    require_text("label", label, error=InvalidSolarSpectrumError)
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
        return SolarSpectrum(Spectrum(SpectralGrid(wl), irr, Quantity.IRRADIANCE), label, False)
    except SpectralError as exc:
        raise InvalidSolarSpectrumError(f"wavelength_nm is not a valid axis: {exc}") from exc


def load_solar_irradiance_text(
    path: str | Path,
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
