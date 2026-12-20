"""Spectral response functions and band integration.

A spectral response function (SRF) ``R(λ) >= 0`` turns a spectrum into one band value, the
normalised band average::

    L_band = ∫ L(λ) R(λ) dλ / ∫ R(λ) dλ

**Quadrature.** On a grid ``λ_i`` with trapezoid weights ``w_i``
(:attr:`SpectralGrid.bin_widths_nm`), ``R`` is evaluated at the grid wavelengths and both
integrals use the trapezoid rule on the products::

    L_band = sum_i L_i q_i,   q_i = w_i R(λ_i) / sum_k w_k R(λ_k)

This is exact whenever ``L·R`` is linear between grid wavelengths, valid on non-uniform
grids, and for smooth, decaying integrands on a uniform grid (a Gaussian SRF a few steps
wide) its error falls faster than any power of the step. The weights ``q_i`` are
non-negative and sum to 1, so a band value always lies between the minimum and maximum of
``L`` over the grid wavelengths where ``R > 0``.

**Partial overlap.** The integrals run over the grid's span only, so a response that
sticks out of the grid is truncated there and renormalised. :meth:`SpectralResponse.coverage`
(and :attr:`BandSet.coverage`) reports the fraction of the response's integral inside the
span; a value below 1 means the band was truncated. A response wholly outside the span
raises :class:`~orss.errors.ResponseOutsideGridError`; one that overlaps the span but falls
between grid wavelengths raises :class:`~orss.errors.ResponseUndersampledError`.

**NaN.** A band is NaN if the spectrum is NaN at any grid wavelength where its weight is
positive; NaN where the weight is zero (including beyond a Gaussian's truncation) has no
effect. Bands are never renormalised over the valid samples.

See ``docs/physics/spectral.md``.
"""

from __future__ import annotations

import math
import numbers
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orss.core._arrays import FloatArray, SparseWeights, as_float_array, frozen, spectral_values
from orss.core.grid import SpectralGrid
from orss.core.spectrum import Quantity, Spectrum
from orss.errors import (
    GridMismatchError,
    InvalidResponseError,
    ResponseOutsideGridError,
    ResponseUndersampledError,
    SpectralError,
)

__all__ = [
    "DEFAULT_TRUNCATION_SIGMA",
    "FWHM_PER_SIGMA",
    "BandSet",
    "GaussianResponse",
    "SpectralResponse",
    "TabulatedResponse",
]

FWHM_PER_SIGMA: float = 2.0 * math.sqrt(2.0 * math.log(2.0))
"""``FWHM = 2 sqrt(2 ln 2) sigma ≈ 2.354820 sigma`` for a Gaussian."""

DEFAULT_TRUNCATION_SIGMA: float = 6.0
"""Gaussian responses are zero beyond ``± 6 sigma`` by default: the discarded tails hold
``erfc(6 / sqrt 2) ≈ 2.0e-9`` of the area."""

_MIN_TRUNCATION_SIGMA = 3.0


class SpectralResponse(ABC):
    """A relative spectral response ``R(λ) >= 0`` of one band (dimensionless).

    Subclasses: :class:`GaussianResponse`, :class:`TabulatedResponse`. The scale of ``R``
    does not matter: band averages are normalised.
    """

    @abstractmethod
    def evaluate(self, wavelength_nm: ArrayLike) -> FloatArray:
        """``R(λ)`` at the given wavelengths (nm); zero outside :attr:`support_nm`."""

    @property
    @abstractmethod
    def support_nm(self) -> tuple[float, float]:
        """``(lo, hi)``, nm: ``R`` is zero outside this closed interval."""

    @property
    @abstractmethod
    def centroid_nm(self) -> float:
        """Effective centre, nm: ``∫ λ R dλ / ∫ R dλ`` over the whole response."""

    @property
    @abstractmethod
    def fwhm_nm(self) -> float:
        """Effective full width at half maximum, nm."""

    @abstractmethod
    def shifted(self, shift_nm: float) -> SpectralResponse:
        """The same response moved by ``shift_nm`` along the wavelength axis (for smile)."""

    @abstractmethod
    def integral_nm(self, lo_nm: float, hi_nm: float) -> float:
        """``∫ R dλ`` over ``[lo_nm, hi_nm]`` intersected with the support, in nm, computed
        exactly from the response's own definition (not from a grid)."""

    def coverage(self, grid: SpectralGrid) -> float:
        """Fraction of ``∫ R dλ`` that lies inside ``[grid.start_nm, grid.stop_nm]``.

        1.0 means the response lies wholly inside the grid's span; 0.0 means wholly
        outside. Computed from the response's definition, not by sampling.
        """
        lo, hi = self.support_nm
        inner = self.integral_nm(max(lo, grid.start_nm), min(hi, grid.stop_nm))
        return min(1.0, inner / self.integral_nm(lo, hi))

    def weights(self, grid: SpectralGrid) -> FloatArray:
        """Band-average weights ``q_i`` on ``grid``, shape ``(n,)``, non-negative, summing to 1.

        ``q_i = w_i R(λ_i) / sum_k w_k R(λ_k)`` with trapezoid weights ``w_i``.

        Raises:
            ResponseOutsideGridError: the response has no part inside the grid's span.
            ResponseUndersampledError: no grid wavelength falls where ``R > 0``.
        """
        if self.coverage(grid) <= 0.0:
            lo, hi = self.support_nm
            raise ResponseOutsideGridError(
                f"response support [{lo!r}, {hi!r}] nm does not overlap the grid "
                f"[{grid.start_nm!r}, {grid.stop_nm!r}] nm"
            )
        weighted = grid.bin_widths_nm * self.evaluate(grid.wavelength_nm)
        total = float(weighted.sum())
        if total <= 0.0:
            lo, hi = self.support_nm
            raise ResponseUndersampledError(
                f"no grid wavelength falls where the response is positive (support "
                f"[{lo!r}, {hi!r}] nm); use a finer grid"
            )
        result: FloatArray = weighted / total
        return result

    def band_average(self, spectrum: Spectrum) -> FloatArray:
        """Normalised band average ``∫ L R dλ / ∫ R dλ`` of ``spectrum``.

        Args:
            spectrum: values ``(..., n)`` in any unit.

        Returns:
            Shape ``(...)`` (a 0-d array for a 1-D spectrum), in the spectrum's unit. NaN
            where the spectrum is NaN at a grid wavelength with positive weight.

        Raises:
            ResponseOutsideGridError, ResponseUndersampledError: see :meth:`weights`.
        """
        result: FloatArray = BandSet([self], spectrum.grid).apply(spectrum)[..., 0]
        return result


def _real(name: str, value: object) -> float:
    """A real number (int, float or NumPy real; not bool or str) as float, else an error."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise InvalidResponseError(f"{name} must be a real number, got {value!r}")
    return float(value)


def _positive_finite(name: str, value: object) -> float:
    number = _real(name, value)
    if not math.isfinite(number) or number <= 0.0:
        raise InvalidResponseError(f"{name} must be finite and > 0, got {value!r}")
    return number


@dataclass(frozen=True, slots=True)
class GaussianResponse(SpectralResponse):
    """A Gaussian response from its centre and FWHM, truncated at ``± truncation_sigma sigma``.

    Equation::

        R(λ) = exp(-(λ - c)^2 / (2 sigma^2))   for |λ - c| <= k sigma,  else 0
        sigma = FWHM / (2 sqrt(2 ln 2)) ≈ FWHM / 2.354820

    The truncation keeps band integration local, so a NaN far from the band does not make
    it NaN, and removes ``erfc(k / sqrt 2)`` of the area (2.0e-9 for the default k = 6).
    For accurate band averages the grid step should be at most about FWHM / 3; at that
    spacing the trapezoid error on a smooth spectrum is below 1e-7 relative.

    Args:
        centre_nm: centre wavelength ``c``, nm, finite.
        fwhm_nm: full width at half maximum, nm, finite, > 0.
        truncation_sigma: ``k``, finite, >= 3.

    Raises:
        InvalidResponseError: on any invalid argument.

    Reference: Schott, *Remote Sensing: The Image Chain Approach*, 2nd ed. (2007),
    section 7.2 (spectral response); the FWHM-sigma relation is standard.
    """

    centre_nm: float
    fwhm_nm: float
    truncation_sigma: float = DEFAULT_TRUNCATION_SIGMA

    def __post_init__(self) -> None:
        centre = _real("centre_nm", self.centre_nm)
        if not math.isfinite(centre):
            raise InvalidResponseError(f"centre_nm must be finite, got {self.centre_nm!r}")
        fwhm = _positive_finite("fwhm_nm", self.fwhm_nm)
        k = _real("truncation_sigma", self.truncation_sigma)
        if not math.isfinite(k) or k < _MIN_TRUNCATION_SIGMA:
            raise InvalidResponseError(
                f"truncation_sigma must be finite and >= {_MIN_TRUNCATION_SIGMA}, got "
                f"{self.truncation_sigma!r}"
            )
        object.__setattr__(self, "centre_nm", centre)
        object.__setattr__(self, "fwhm_nm", fwhm)
        object.__setattr__(self, "truncation_sigma", k)

    @property
    def sigma_nm(self) -> float:
        """Standard deviation ``sigma = FWHM / (2 sqrt(2 ln 2))``, nm."""
        return self.fwhm_nm / FWHM_PER_SIGMA

    @property
    def support_nm(self) -> tuple[float, float]:
        half = self.truncation_sigma * self.sigma_nm
        return (self.centre_nm - half, self.centre_nm + half)

    @property
    def centroid_nm(self) -> float:
        """Equal to ``centre_nm`` (the truncation is symmetric)."""
        return self.centre_nm

    def evaluate(self, wavelength_nm: ArrayLike) -> FloatArray:
        wl = as_float_array(wavelength_nm, name="wavelength_nm")
        z = (wl - self.centre_nm) / self.sigma_nm
        result: FloatArray = np.where(np.abs(z) <= self.truncation_sigma, np.exp(-0.5 * z * z), 0.0)
        return result

    def integral_nm(self, lo_nm: float, hi_nm: float) -> float:
        lo_s, hi_s = self.support_nm
        lo, hi = max(lo_nm, lo_s), min(hi_nm, hi_s)
        if hi <= lo:
            return 0.0
        scale = self.sigma_nm * math.sqrt(2.0)
        za, zb = (lo - self.centre_nm) / scale, (hi - self.centre_nm) / scale
        # ∫_a^b exp(-x^2 / (2 s^2)) dx = s sqrt(π/2) [erf(b / (s sqrt 2)) - erf(a / (s sqrt 2))]
        return self.sigma_nm * math.sqrt(math.pi / 2.0) * (math.erf(zb) - math.erf(za))

    def shifted(self, shift_nm: float) -> GaussianResponse:
        return GaussianResponse(
            self.centre_nm + _real("shift_nm", shift_nm), self.fwhm_nm, self.truncation_sigma
        )


@dataclass(frozen=True, slots=True)
class TabulatedResponse(SpectralResponse):
    """A response tabulated at wavelengths, linear between them and zero outside the table.

    Equation: ``R(λ)`` is the piecewise-linear interpolant of the table on
    ``[λ_0, λ_{n-1}]`` and 0 elsewhere. If the table does not end in zeros the response is
    cut off at its ends.

    Effective values are computed exactly for that piecewise-linear function:
    :attr:`centroid_nm` is ``∫ λ R dλ / ∫ R dλ``; :attr:`fwhm_nm` is the distance between
    the outermost wavelengths where ``R`` crosses half its maximum (linear interpolation),
    or NaN if ``R`` is still at or above half maximum at an end of the table.

    Args:
        spectrum: a 1-D :class:`Spectrum` with quantity ``RESPONSE``: finite, >= 0, with at
            least one positive value. Use :meth:`from_arrays` to build one from arrays.

    Raises:
        InvalidResponseError: on any invalid table.
    """

    spectrum: Spectrum

    def __post_init__(self) -> None:
        spec = self.spectrum
        if not isinstance(spec, Spectrum):
            raise InvalidResponseError(f"spectrum must be a Spectrum, got {type(spec).__name__}")
        if spec.quantity is not Quantity.RESPONSE:
            raise InvalidResponseError(
                f"a tabulated response needs quantity 'response', got {spec.quantity.value!r}"
            )
        if spec.values.ndim != 1:
            raise InvalidResponseError(
                f"a tabulated response must be 1-D, got shape {spec.values.shape}"
            )
        values = spec.values
        if not np.isfinite(values).all():
            raise InvalidResponseError("a tabulated response must not contain NaN")
        if (values < 0.0).any():
            raise InvalidResponseError("a tabulated response must be >= 0 everywhere")
        if not (values > 0.0).any():
            raise InvalidResponseError("a tabulated response must be positive somewhere")

    @classmethod
    def from_arrays(cls, wavelength_nm: ArrayLike, response: ArrayLike) -> TabulatedResponse:
        """Build from wavelengths (nm, a valid :class:`SpectralGrid`) and response values.

        Raises:
            InvalidResponseError: invalid wavelengths or values.
        """
        try:
            grid = SpectralGrid(wavelength_nm)
            spectrum = Spectrum(grid, response, Quantity.RESPONSE)
        except SpectralError as exc:
            raise InvalidResponseError(f"invalid tabulated response: {exc}") from exc
        return cls(spectrum)

    @property
    def wavelength_nm(self) -> FloatArray:
        """Table wavelengths, nm."""
        return self.spectrum.wavelength_nm

    @property
    def response(self) -> FloatArray:
        """Table values (relative, dimensionless)."""
        return self.spectrum.values

    @property
    def support_nm(self) -> tuple[float, float]:
        return (self.spectrum.grid.start_nm, self.spectrum.grid.stop_nm)

    def evaluate(self, wavelength_nm: ArrayLike) -> FloatArray:
        wl = as_float_array(wavelength_nm, name="wavelength_nm")
        result: FloatArray = np.interp(wl, self.wavelength_nm, self.response, left=0.0, right=0.0)
        return np.asarray(result, dtype=np.float64)

    def integral_nm(self, lo_nm: float, hi_nm: float) -> float:
        x, y = self.wavelength_nm, self.response
        lo, hi = max(lo_nm, float(x[0])), min(hi_nm, float(x[-1]))
        if hi <= lo:
            return 0.0
        inner = (x > lo) & (x < hi)
        xs = np.concatenate(([lo], x[inner], [hi]))
        ys = np.interp(xs, x, y)
        # The trapezoid rule on the table's own breakpoints is exact for a piecewise-linear R.
        return float(np.sum(0.5 * (ys[1:] + ys[:-1]) * np.diff(xs)))

    @property
    def centroid_nm(self) -> float:
        a, b = self.wavelength_nm[:-1], self.wavelength_nm[1:]
        ra, rb = self.response[:-1], self.response[1:]
        h = b - a
        # Exact ∫ λ R dλ on [a, b] for linear R: h/6 [R_a (2a + b) + R_b (a + 2b)].
        first_moment = float(np.sum(h / 6.0 * (ra * (2.0 * a + b) + rb * (a + 2.0 * b))))
        area = float(np.sum(0.5 * h * (ra + rb)))
        return first_moment / area

    @property
    def fwhm_nm(self) -> float:
        x, y = self.wavelength_nm, self.response
        half = 0.5 * float(y.max())
        above = np.flatnonzero(y >= half)
        i, j = int(above[0]), int(above[-1])
        if i == 0 or j == y.size - 1:
            return math.nan
        left = x[i - 1] + (half - y[i - 1]) / (y[i] - y[i - 1]) * (x[i] - x[i - 1])
        right = x[j] + (y[j] - half) / (y[j] - y[j + 1]) * (x[j + 1] - x[j])
        return float(right - left)

    def shifted(self, shift_nm: float) -> TabulatedResponse:
        return TabulatedResponse.from_arrays(
            self.wavelength_nm + _real("shift_nm", shift_nm), self.response
        )


class BandSet:
    """Many spectral responses compiled once into a band-averaging operator on one grid.

    The operator is a weight matrix ``Q`` of shape ``(n_bands, n)`` whose row ``b`` holds the
    band-average weights of response ``b`` (:meth:`SpectralResponse.weights`): non-negative,
    summing to 1. Applying it to values of shape ``(..., n)`` is one sparse matrix product,
    returning ``(..., n_bands)``. NaN follows the module's rule: a band is NaN if and only
    if the input is NaN where that band's weight is positive.

    Spectral smile is modelled by :meth:`shifted`, which returns a new band set with each
    band's centre moved by its own shift.

    Args:
        responses: one or more spectral responses, in band order.
        grid: the wavelength grid the inputs will be on.

    Raises:
        InvalidResponseError: no responses, or an element that is not a SpectralResponse.
        ResponseOutsideGridError, ResponseUndersampledError: for any band (the message names
            it).
    """

    __slots__ = ("_coverage", "_grid", "_responses", "_weights")

    def __init__(self, responses: Sequence[SpectralResponse], grid: SpectralGrid) -> None:
        resp = tuple(responses)
        if not resp:
            raise InvalidResponseError("a BandSet needs at least one response")
        for index, response in enumerate(resp):
            if not isinstance(response, SpectralResponse):
                raise InvalidResponseError(
                    f"responses[{index}] must be a SpectralResponse, got {type(response).__name__}"
                )
        rows: list[NDArray[np.intp]] = []
        cols: list[NDArray[np.intp]] = []
        vals: list[FloatArray] = []
        coverage = np.empty(len(resp), dtype=np.float64)
        for band, response in enumerate(resp):
            try:
                weights = response.weights(grid)
            except (ResponseOutsideGridError, ResponseUndersampledError) as exc:
                raise type(exc)(f"band {band} ({response!r}): {exc}") from exc
            nonzero = np.flatnonzero(weights)
            rows.append(np.full(nonzero.size, band, dtype=np.intp))
            cols.append(nonzero)
            vals.append(weights[nonzero])
            coverage[band] = response.coverage(grid)
        self._responses = resp
        self._grid = grid
        self._coverage = frozen(coverage)
        self._weights = SparseWeights(
            np.concatenate(rows),
            np.concatenate(cols),
            np.concatenate(vals),
            (len(resp), grid.size),
            np.ones(len(resp), dtype=bool),
        )

    @classmethod
    def from_gaussians(
        cls,
        centre_nm: ArrayLike,
        fwhm_nm: ArrayLike,
        grid: SpectralGrid,
        truncation_sigma: float = DEFAULT_TRUNCATION_SIGMA,
    ) -> BandSet:
        """Gaussian bands from centres and FWHMs (nm); ``fwhm_nm`` may be a scalar.

        Raises:
            InvalidResponseError: shapes that do not broadcast to 1-D, or invalid values.
        """
        centres = as_float_array(centre_nm, name="centre_nm")
        widths = as_float_array(fwhm_nm, name="fwhm_nm")
        if centres.ndim != 1 or widths.ndim > 1:
            raise InvalidResponseError(
                f"centre_nm must be 1-D and fwhm_nm a scalar or 1-D, got shapes "
                f"{centres.shape} and {widths.shape}"
            )
        try:
            centres, widths = np.broadcast_arrays(centres, widths)
        except ValueError as exc:
            raise InvalidResponseError(
                f"centre_nm {centres.shape} and fwhm_nm {widths.shape} do not match"
            ) from exc
        responses = [
            GaussianResponse(float(c), float(w), truncation_sigma)
            for c, w in zip(centres, widths, strict=True)
        ]
        return cls(responses, grid)

    @property
    def grid(self) -> SpectralGrid:
        """The wavelength grid of the inputs."""
        return self._grid

    @property
    def responses(self) -> tuple[SpectralResponse, ...]:
        """The responses, in band order."""
        return self._responses

    @property
    def n_bands(self) -> int:
        """Number of bands."""
        return len(self._responses)

    def __len__(self) -> int:
        return self.n_bands

    @property
    def weights(self) -> FloatArray:
        """Dense weight matrix ``(n_bands, n)``; rows are non-negative and sum to 1. A new
        read-only array on every access: cache it if you need it repeatedly."""
        return self._weights.dense()

    @property
    def coverage(self) -> FloatArray:
        """Per band, the fraction of the response's integral inside the grid's span,
        ``(n_bands,)``. Below 1 means the band was truncated at a grid end."""
        return self._coverage

    @property
    def centroid_nm(self) -> FloatArray:
        """Per band, the effective centre as realised on the grid, ``sum_i q_i λ_i``, nm."""
        return self._weights.apply(self._grid.wavelength_nm)

    def apply(self, values: Spectrum | ArrayLike) -> FloatArray:
        """Band averages of ``values``.

        Args:
            values: a :class:`Spectrum` on :attr:`grid`, or an array of shape ``(..., n)``
                (any real dtype or memory order; NaN allowed, infinities refused).

        Returns:
            Shape ``(..., n_bands)``, float64, in the input's unit.

        Raises:
            GridMismatchError: a spectrum on another grid.
            SpectrumShapeError: trailing dimension not ``n``.
            InvalidSpectrumError: non-real or infinite values.
        """
        if isinstance(values, Spectrum):
            if values.grid != self._grid:
                raise GridMismatchError(
                    f"spectrum grid {values.grid!r} differs from the band set's grid "
                    f"{self._grid!r}; resample it first"
                )
            array = values.values
        else:
            array = spectral_values(values, self._grid.size, name="values")
        return self._weights.apply(array)

    def shifted(self, shift_nm: ArrayLike) -> BandSet:
        """A band set with band ``b``'s response moved by ``shift_nm[b]`` nm (smile).

        Args:
            shift_nm: a scalar (all bands) or shape ``(n_bands,)``, nm, finite.

        Raises:
            InvalidResponseError: wrong shape or non-finite shifts.
            ResponseOutsideGridError, ResponseUndersampledError: a shifted band leaves the
                grid.
        """
        shifts = as_float_array(shift_nm, name="shift_nm")
        if shifts.ndim > 1 or (shifts.ndim == 1 and shifts.size != self.n_bands):
            raise InvalidResponseError(
                f"shift_nm must be a scalar or have shape ({self.n_bands},), got {shifts.shape}"
            )
        if not np.isfinite(shifts).all():
            raise InvalidResponseError("shift_nm must be finite")
        per_band = np.broadcast_to(shifts, (self.n_bands,))
        return BandSet(
            [r.shifted(float(s)) for r, s in zip(self._responses, per_band, strict=True)],
            self._grid,
        )

    def __repr__(self) -> str:
        return f"BandSet(n_bands={self.n_bands}, grid={self._grid!r})"
