"""Spectral response functions and band integration.

A spectral response function (SRF) ``R(λ) >= 0`` turns a spectrum into one band value, the
normalised band average over wavelength (the ``dλ`` measure)::

    L_band = ∫ L(λ) R(λ) dλ / ∫ R(λ) dλ

``R`` is an energy response on a vacuum-wavelength axis. A per-photon (quantum-efficiency)
response must be multiplied by ``λ`` first; a response tabulated in air wavelengths must be
converted to vacuum. See ``docs/science/physics/spectral.md`` section 5.

**Quadrature.** Band weights ``q_i`` on the grid, non-negative and summing to 1, so that
``L_band = sum_i q_i L_i``. Three choices of ``quadrature``:

* ``"auto"`` (default everywhere): ``"nodal"`` for :class:`GaussianResponse` and
  :class:`SuperGaussianResponse`, ``"projected"`` for :class:`TabulatedResponse`. A
  :class:`BandSet` may therefore mix rules; :attr:`BandSet.quadratures` reports the rule used
  per band.
* ``"nodal"``: ``q_i ∝ w_i R(λ_i)`` with trapezoid weights ``w_i``. Exact when ``L·R`` is
  linear between grid wavelengths; for a smooth response on a *uniform* grid the error falls
  faster than any power of the step. Second order on non-uniform grids and at a hard cut by
  a grid end. Requested explicitly for a table, the guard can miss unresolved sub-structure
  (it compares whole-band moments, and errors can cancel between parts of a band; the worst
  accepted case among 160 random comb-like tables was 0.4 % of the spectrum amplitude).
* ``"projected"``: ``q_i ∝ ∫ φ_i(λ) R(λ) dλ`` with ``φ_i`` the grid's hat functions,
  computed exactly from the response's definition. The band value is *exact for the linearly
  interpolated spectrum*: exact centroid on any grid, right for steep-edged responses,
  non-uniform grids, bands cut by a grid end and FWHM/step below the nodal threshold, but it
  widens the effective response by the interpolation (variance + ~h^2/6), so on a uniform
  grid with a resolved spectrum nodal is far more accurate. **The guard does not protect this
  rule**: its centroid is exact by construction and its expected width includes its own
  broadening, so no comparison could fail. It is the caller's responsibility that the
  *spectrum* is resolved by the grid.

**Guard (nodal rule only).** The realised centroid and rms width of the weights are compared
with the response's exact values over the grid's span, for the band as given and for the band
shifted by sub-step offsets spanning one local grid step (so acceptance does not depend on
where the band sits relative to the nodes, and a band set that is accepted can be shifted for
smile). A band the grid does not resolve raises
:class:`~orss.errors.ResponseUndersampledError` instead of returning a silently wrong value.
The tolerances are the same for every band, cut by a grid end or not. A band whose response
is cut by a grid end so that less than ``min_coverage`` (default 0.999) of its integral lies
on the grid raises :class:`~orss.errors.ResponseTruncatedError`; lower ``min_coverage`` to
accept the truncation and renormalisation (the guard then compares with the exact moments of
the truncated, renormalised response).

**NaN.** A band is NaN if the spectrum is NaN at any grid wavelength where its weight is
positive; NaN where the weight is zero has no effect. No renormalisation over valid samples.
"""

from __future__ import annotations

import decimal
import math
import numbers
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import gamma, gammainc, gammaincc

from orss.core._arrays import (
    DEFAULT_MAX_OUTPUT_BYTES,
    DenseWeights,
    FloatArray,
    as_float_array,
    frozen,
)
from orss.core.grid import SpectralGrid, require_grid
from orss.core.spectrum import Quantity, Spectrum
from orss.errors import (
    GridMismatchError,
    InvalidResponseError,
    ResponseOutsideGridError,
    ResponseTruncatedError,
    ResponseUndersampledError,
    SpectralError,
)

__all__ = [
    "DEFAULT_MIN_COVERAGE",
    "DEFAULT_TRUNCATION_SIGMA",
    "FWHM_PER_SIGMA",
    "BandSet",
    "GaussianResponse",
    "Quadrature",
    "SpectralResponse",
    "SuperGaussianResponse",
    "TabulatedResponse",
]

Quadrature = Literal["auto", "nodal", "projected"]
"""What a caller may ask for; ``"auto"`` resolves per response (see the module docstring)."""

Rule = Literal["nodal", "projected"]
"""A resolved quadrature rule."""

FWHM_PER_SIGMA: float = 2.0 * math.sqrt(2.0 * math.log(2.0))
"""``FWHM = 2 sqrt(2 ln 2) sigma ≈ 2.354820 sigma`` for a Gaussian."""

DEFAULT_TRUNCATION_SIGMA: float = 6.0
"""Peaked responses are zero where they fall below ``exp(-k^2/2)`` with ``k = 6`` by
default (``± 6 sigma`` for a Gaussian; the discarded tails hold 2.0e-9 of its area)."""

MIN_TRUNCATION_SIGMA: float = 4.0
"""Smallest allowed ``truncation_sigma``. At 3 the cut discards 0.27 % of a Gaussian's area
and a node crossing the cut changes the band by ~0.3 %, which shows as striping under smile;
at 4 these are 6e-5 and below."""

DEFAULT_MIN_COVERAGE: float = 0.999
"""Default smallest fraction of a response's integral that must lie on the grid."""

CENTROID_TOLERANCE_FWHM: float = 1e-3
"""Guard: the realised centroid may differ from the exact one by at most this times FWHM,
for every band (cut by a grid end or not)."""

MIN_WAVELENGTH_NM: float = 1e-6
MAX_WAVELENGTH_NM: float = 1e12
"""Accepted range of response centres, widths and tabulated wavelengths, nm. Generous (far
beyond gamma rays to radio waves) so that the cubes of a width in the moment formulas stay
inside float64."""

MAX_TRUNCATION_SIGMA: float = 40.0
"""Largest ``truncation_sigma``: ``exp(-k^2/2)`` is already 1e-348 (zero in float64) at 40."""

GUARD_OFFSETS: int = 16
"""Number of equally spaced sub-step offsets (fractions j/16 of the local grid step) at which
the nodal guard evaluates a band. The Gaussian threshold is FWHM/step 1.52; with 16 phases the
sampled worst case is within 1e-3 of the continuous one."""

RMS_WIDTH_TOLERANCE: float = 0.05
"""Guard: the realised rms width may differ from the expected one by at most this fraction.

Chosen between two measured regimes. A Gaussian at FWHM/step 2 is realised to 2e-5 and at
FWHM/step 1 is off by up to 20 % (and its centroid by 6e-2 FWHM). A tabulated response is
a piecewise-linear model of the true one; sampled on a grid aligned with its own table it
is realised narrower by ``h_table^2 / 6`` in variance (1.8 % in rms for a 5 nm Gaussian
tabulated every 1 nm, 4.8 % at 3 nm), which is a property of the table, not a failure, so
the tolerance must exceed that. Steep-edged responses on coarse grids (a 21 nm flat top with
1 nm edges on a 5 nm grid) are off by more than 5 % and are refused."""

_LN2 = math.log(2.0)
_QUADRATURES = ("auto", "nodal", "projected")
_SMALL_U = 1e-12
"""Below this ``u = ln2 (2x/FWHM)^p`` the response is 1 to within 1e-12 and the moment integral
is the leading term of its series, ``∫_0^y t^m dt = y^(m+1)/(m+1)``; the incomplete-gamma form
would underflow (``u`` is 0 in float64 for order 100 at FWHM/step above ~3000)."""
_MIN_ORDER, _MAX_ORDER = 2.0, 100.0


def _real(name: str, value: object) -> float:
    """A real number (int, float or NumPy real; not bool or str) as float, else an error."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise InvalidResponseError(f"{name} must be a real number, got {value!r}")
    try:
        return float(value)
    except OverflowError as exc:
        raise InvalidResponseError(f"{name} is outside the float64 range: {value!r}") from exc


def _positive_finite(name: str, value: object) -> float:
    number = _real(name, value)
    if not math.isfinite(number) or number <= 0.0:
        raise InvalidResponseError(f"{name} must be finite and > 0, got {value!r}")
    return number


def _finite_real(name: str, value: object) -> float:
    number = _real(name, value)
    if not math.isfinite(number):
        raise InvalidResponseError(f"{name} must be finite, got {value!r}")
    return number


def _in_range(name: str, value: float, lo: float, hi: float) -> float:
    if not lo <= value <= hi:
        raise InvalidResponseError(f"{name} must be between {lo:g} and {hi:g} nm, got {value!r}")
    return value


def _distinct(a: float, b: float) -> tuple[str, str]:
    """Format two different numbers with enough digits (at least 6) to tell them apart."""
    for digits in range(6, 18):
        text_a, text_b = f"{a:.{digits}g}", f"{b:.{digits}g}"
        if text_a != text_b or digits == 17:  # 17 significant digits tell any two doubles apart
            return text_a, text_b
    raise AssertionError("unreachable")  # pragma: no cover


def _round_outward(value: float, *, up: bool) -> float:
    """``value`` rounded to 6 significant digits, upwards or downwards (never to nearest), so
    that the number printed with ``.6g`` is at or beyond ``value``."""
    context = decimal.Context(prec=6, rounding=decimal.ROUND_CEILING if up else decimal.ROUND_FLOOR)
    return float(context.create_decimal(decimal.Decimal(value)))


def _check_options(quadrature: object, min_coverage: object) -> tuple[Quadrature, float]:
    if quadrature not in _QUADRATURES:
        raise InvalidResponseError(
            f"quadrature must be 'auto', 'nodal' or 'projected', got {quadrature!r}"
        )
    coverage = _real("min_coverage", min_coverage)
    if not 0.0 <= coverage <= 1.0:
        raise InvalidResponseError(f"min_coverage must be between 0 and 1, got {coverage!r}")
    return cast(Quadrature, quadrature), coverage


class SpectralResponse(ABC):
    """A relative spectral response ``R(λ) >= 0`` of one band (dimensionless, energy units,
    vacuum wavelength).

    Subclasses: :class:`GaussianResponse`, :class:`SuperGaussianResponse`,
    :class:`TabulatedResponse`. The scale of ``R`` does not matter: band averages are
    normalised. Every subclass computes integrals and moments exactly from its own
    definition (closed forms or exact piecewise polynomials), never by sampling a grid.
    """

    __slots__ = ()

    # ------------------------------------------------------------------ to implement

    @abstractmethod
    def evaluate(self, wavelength_nm: ArrayLike) -> FloatArray:
        """``R(λ)`` at the given wavelengths (nm); zero outside :attr:`support_nm`."""

    @property
    @abstractmethod
    def support_nm(self) -> tuple[float, float]:
        """``(lo, hi)``, nm: ``R`` is zero outside this closed interval."""

    @property
    @abstractmethod
    def fwhm_nm(self) -> float:
        """Full width at half maximum, nm."""

    @property
    @abstractmethod
    def peak_response(self) -> float:
        """The maximum of ``R``."""

    @abstractmethod
    def shifted(self, shift_nm: float) -> SpectralResponse:
        """The same response moved by ``shift_nm`` along the wavelength axis (for smile)."""

    @property
    @abstractmethod
    def _origin_nm(self) -> float:
        """Reference wavelength for the moments (near the centroid, for precision)."""

    @abstractmethod
    def _moments(self, a: FloatArray, b: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Exact ``∫_a^b (λ - o)^p R dλ`` for p = 0, 1, 2 and each interval ``a <= b``."""

    # ------------------------------------------------------------------ exact properties

    def integral_nm(self, lo_nm: float, hi_nm: float) -> float:
        """``∫ R dλ`` over ``[lo_nm, hi_nm]`` intersected with the support, in nm, computed
        exactly from the response's own definition (not from a grid).

        Raises:
            InvalidResponseError: a bound that is not a finite real number.
        """
        lo_nm = _finite_real("lo_nm", lo_nm)
        hi_nm = _finite_real("hi_nm", hi_nm)
        lo_s, hi_s = self.support_nm
        lo, hi = max(lo_nm, lo_s), min(hi_nm, hi_s)
        if hi <= lo:
            return 0.0
        m0 = self._moments(np.array([lo]), np.array([hi]))[0]
        return max(0.0, float(m0[0]))

    def _summary(self, lo_nm: float, hi_nm: float) -> tuple[float, float, float]:
        """``(∫R, centroid, variance)`` of ``R`` restricted to ``[lo_nm, hi_nm]``.

        Callers guarantee that the interval carries a positive part of the response (the
        whole support, or the grid span when the coverage is positive).
        """
        lo_s, hi_s = self.support_nm
        lo, hi = max(lo_nm, lo_s), min(hi_nm, hi_s)
        m0, m1, m2 = (float(m[0]) for m in self._moments(np.array([lo]), np.array([hi])))
        shift = m1 / m0
        return m0, self._origin_nm + shift, max(0.0, m2 / m0 - shift * shift)

    @property
    def centroid_nm(self) -> float:
        """Effective centre, nm: ``∫ λ R dλ / ∫ R dλ`` over the whole response."""
        return self._summary(*self.support_nm)[1]

    @property
    def rms_width_nm(self) -> float:
        """Rms width, nm: ``sqrt(∫ (λ - centroid)^2 R dλ / ∫ R dλ)`` (sigma for a Gaussian, up to
        its truncation)."""
        return math.sqrt(self._summary(*self.support_nm)[2])

    @property
    def equivalent_width_nm(self) -> float:
        """Equivalent width, nm: ``∫ R dλ / max R`` (the width of a boxcar of the same peak
        and area; ``sqrt(2π) sigma ≈ 1.0645 FWHM`` for a Gaussian)."""
        return self.integral_nm(*self.support_nm) / self.peak_response

    def coverage(self, grid: SpectralGrid) -> float:
        """Fraction of ``∫ R dλ`` that lies inside ``[grid.start_nm, grid.stop_nm]``.

        1.0 means the response lies wholly inside the grid's span; 0.0 means wholly
        outside (or only a negligible tail inside). Computed exactly, not by sampling.
        """
        grid = require_grid("grid", grid)
        lo, hi = self.support_nm
        inner = self.integral_nm(max(lo, grid.start_nm), min(hi, grid.stop_nm))
        return min(1.0, inner / self.integral_nm(lo, hi))

    # ------------------------------------------------------------------ weights

    def _auto_rule(self) -> Rule:
        """The rule ``quadrature="auto"`` resolves to for this response."""
        return "nodal"

    def _resolve(self, quadrature: Quadrature) -> Rule:
        return self._auto_rule() if quadrature == "auto" else quadrature

    def weights(
        self,
        grid: SpectralGrid,
        *,
        quadrature: Quadrature = "auto",
        min_coverage: float = DEFAULT_MIN_COVERAGE,
    ) -> FloatArray:
        """Band-average weights ``q_i`` on ``grid``, shape ``(n,)``, non-negative, summing to 1.

        Args:
            grid: the wavelength grid.
            quadrature: ``"auto"`` (default: nodal for Gaussian and super-Gaussian responses,
                projected for tables), ``"nodal"`` (``q_i ∝ w_i R(λ_i)``) or ``"projected"``
                (``q_i ∝ ∫ φ_i R dλ``); see the module docstring. Under ``"projected"`` the
                band value is exact for the linearly interpolated spectrum and no guard
                applies: that the spectrum is resolved by the grid is the caller's
                responsibility. Requesting ``"nodal"`` for a tabulated response, the guard
                can miss unresolved sub-structure of the table.
            min_coverage: smallest acceptable :meth:`coverage`, 0 to 1.

        Raises:
            ResponseOutsideGridError: the response has no (non-negligible) part on the grid.
            ResponseTruncatedError: coverage below ``min_coverage``.
            ResponseUndersampledError: the nodal rule on a grid that does not resolve the
                response (realised centroid or rms width outside the guard tolerances, or
                no weight at all).
            InvalidResponseError: invalid ``quadrature`` or ``min_coverage``.
        """
        quad, min_cov = _check_options(quadrature, min_coverage)
        rule = self._resolve(quad)
        return self._weights_and_coverage(require_grid("grid", grid), rule, min_cov)[0]

    def _weights_and_coverage(
        self, grid: SpectralGrid, rule: Rule, min_coverage: float
    ) -> tuple[FloatArray, float]:
        coverage = self.coverage(grid)
        lo, hi = self.support_nm
        if coverage <= 0.0:
            if lo < grid.stop_nm and hi > grid.start_nm:
                detail = (
                    "overlaps the grid only where the response is zero or negligible (its "
                    "share of the response integral is 0 in float64)"
                )
            else:
                detail = "does not overlap the grid"
            raise ResponseOutsideGridError(
                f"response support [{lo!r}, {hi!r}] nm {detail} "
                f"[{grid.start_nm!r}, {grid.stop_nm!r}] nm"
            )
        if coverage < min_coverage:
            shown, shown_min = _distinct(coverage, min_coverage)
            raise ResponseTruncatedError(
                f"only {shown} of the response integral lies on the grid "
                f"[{grid.start_nm!r}, {grid.stop_nm!r}] nm (min_coverage {shown_min}); "
                f"{self._margin_advice(grid, min_coverage)}, or pass a lower min_coverage to "
                "accept truncation and renormalisation"
            )
        raw = self._nodal_raw(grid) if rule == "nodal" else self._projected_raw(grid)
        total = float(raw.sum())
        if not total > 0.0:
            remedy = (
                "use a finer grid or quadrature='projected'"
                if rule == "nodal"
                else (
                    "the grid has no wavelength at or next to the response's positive part; extend "
                    "or refine the grid"
                )
            )
            raise ResponseUndersampledError(
                f"no grid wavelength falls where the response is positive (support "
                f"[{lo!r}, {hi!r}] nm); {remedy}"
            )
        q: FloatArray = raw / total
        if rule == "nodal":
            self._nodal_guard(grid, coverage)
        return q, coverage

    def _margin_advice(self, grid: SpectralGrid, min_coverage: float) -> str:
        lo, hi = self.support_nm
        total = self.integral_nm(lo, hi)
        cut_low, cut_high = lo < grid.start_nm, hi > grid.stop_nm
        if cut_low and cut_high:
            return f"the grid must span the response support [{lo!r}, {hi!r}] nm"

        def needed(inner: Callable[[float], float], a: float, b: float) -> float:
            for _ in range(80):  # bisection on a monotone function; 80 halvings reach ulp
                mid = 0.5 * (a + b)
                # The predicate of coverage() itself, so that the advice is sufficient.
                if min(1.0, inner(mid) / total) >= min_coverage:
                    b = mid
                else:
                    a = mid
            return b

        if cut_high:
            edge = _round_outward(
                needed(lambda u: self.integral_nm(lo, u), grid.stop_nm, hi), up=True
            )
            return f"extend the grid to end at {edge:.6g} nm or beyond"
        edge = _round_outward(
            -needed(lambda v: self.integral_nm(-v, hi), -grid.start_nm, -lo), up=False
        )
        return f"extend the grid to start at {edge:.6g} nm or below"

    def _span_nodes(self, grid: SpectralGrid) -> tuple[int, int]:
        """Node index range ``[i0, i1)`` inside the support."""
        lo, hi = self.support_nm
        wl = grid.wavelength_nm
        return int(np.searchsorted(wl, lo, side="left")), int(np.searchsorted(wl, hi, side="right"))

    def _nodal_raw(self, grid: SpectralGrid) -> FloatArray:
        i0, i1 = self._span_nodes(grid)
        raw = np.zeros(grid.size, dtype=np.float64)
        raw[i0:i1] = grid.bin_widths_nm[i0:i1] * self.evaluate(grid.wavelength_nm[i0:i1])
        return raw

    def _projected_raw(self, grid: SpectralGrid) -> FloatArray:
        lo, hi = self.support_nm
        wl = grid.wavelength_nm
        n = wl.size
        k0 = max(int(np.searchsorted(wl, lo, side="right")) - 1, 0)
        k1 = min(int(np.searchsorted(wl, hi, side="left")), n - 1)
        raw = np.zeros(n, dtype=np.float64)
        a, b = wl[k0:k1], wl[k0 + 1 : k1 + 1]
        m0, m1, _ = self._moments(np.maximum(a, lo), np.minimum(b, hi))
        o = self._origin_nm
        h = b - a
        left = np.maximum(((b - o) * m0 - m1) / h, 0.0)
        right = np.maximum((m1 - (a - o) * m0) / h, 0.0)
        np.add.at(raw, np.arange(k0, k1), left)
        np.add.at(raw, np.arange(k0 + 1, k1 + 1), right)
        return raw

    def _nodal_guard(self, grid: SpectralGrid, coverage: float) -> None:
        """Refuse a band the nodal rule does not resolve: realised centroid or rms width off
        by more than the tolerances from the exact moments of the response over the grid span.

        Evaluated for the band as given and shifted by ``GUARD_OFFSETS`` equally spaced
        fractions of the local grid step (vectorised over the offsets), against the exact moments
        of the shifted response over the span, so that acceptance does not depend on where the
        band sits relative to the nodes. Not applied to the projected rule, whose centroid is
        exact by construction and whose expected width includes its own broadening: the
        comparison could never fail.
        """
        wl = grid.wavelength_nm
        lo, hi = self.support_nm
        i0, i1 = self._span_nodes(grid)
        local = np.diff(wl[max(i0 - 1, 0) : min(i1 + 1, wl.size)])
        step = float(np.median(local)) if local.size else float(np.median(np.diff(wl)))
        shifts = step * np.arange(GUARD_OFFSETS) / GUARD_OFFSETS
        o = self._origin_nm

        # Exact moments of each shifted response over the grid span (the shifted response over
        # the span is the unshifted one over the span moved back by the shift).
        a = np.maximum(grid.start_nm - shifts, lo)
        b = np.minimum(grid.stop_nm - shifts, hi)
        m0, m1, m2 = self._moments(a, b)
        valid = m0 > 0.0
        safe_m0 = np.where(valid, m0, 1.0)
        drift = m1 / safe_m0
        exact_mean = o + shifts + drift
        exact_var = np.maximum(0.0, m2 / safe_m0 - drift * drift)

        # Realised moments of the nodal weights of each shifted response.
        j1 = int(np.searchsorted(wl, hi + float(shifts[-1]), side="right"))
        x = wl[i0:j1]
        raw = grid.bin_widths_nm[i0:j1] * self.evaluate(x[None, :] - shifts[:, None])
        total = raw.sum(axis=1)
        if not (total[valid] > 0.0).all():
            bad = float(shifts[valid & ~(total > 0.0)][0])
            raise ResponseUndersampledError(
                f"when shifted by {bad:.3g} nm no grid wavelength falls where the response is "
                f"positive (grid step about {step:.3g} nm); use a finer grid or "
                "quadrature='projected'"
            )
        q = raw / np.where(total > 0.0, total, 1.0)[:, None]
        mean = np.sum(q * x[None, :], axis=1)
        var = np.sum(q * (x[None, :] - mean[:, None]) ** 2, axis=1)

        scale = (
            self.fwhm_nm
            if math.isfinite(self.fwhm_nm)
            else FWHM_PER_SIGMA * math.sqrt(float(exact_var[0]))
        )
        centroid_error = np.abs(mean - exact_mean)
        expected_rms = np.sqrt(exact_var)
        width_error = np.abs(np.sqrt(var) - expected_rms) / np.where(valid, expected_rms, 1.0)
        c_ratio = np.where(valid, centroid_error / (CENTROID_TOLERANCE_FWHM * scale), 0.0)
        w_ratio = np.where(valid, width_error / RMS_WIDTH_TOLERANCE, 0.0)
        worst = int(np.argmax(np.maximum(c_ratio, w_ratio)))
        if max(c_ratio[worst], w_ratio[worst]) <= 1.0:
            return

        where = "" if worst == 0 else f" (band shifted by {shifts[worst]:.3g} nm)"
        if c_ratio[worst] >= w_ratio[worst]:
            what = (
                f"realised band centre {mean[worst]:.6g} nm differs from the response's "
                f"{exact_mean[worst]:.6g} nm by {centroid_error[worst]:.3g} nm "
                f"(tolerance {CENTROID_TOLERANCE_FWHM} FWHM)"
            )
        else:
            what = (
                f"realised rms width {math.sqrt(var[worst]):.4g} nm differs from the expected "
                f"{expected_rms[worst]:.4g} nm by {100 * width_error[worst]:.3g} % (tolerance "
                f"{100 * RMS_WIDTH_TOLERANCE:.3g} %)"
            )
        if coverage < 1.0:
            advice = (
                f"the band is cut by the grid end (coverage {coverage:.6g}) and the nodal rule "
                "is only second order at a hard cut: use quadrature='projected', which is exact "
                "in centroid at a cut, or extend the grid so that the band lies wholly on it"
            )
            if scale / step < 2.0:
                advice += (
                    f"; the grid is also coarse for this band (FWHM/step {scale / step:.3g}), "
                    "so a finer step is needed as well"
                )
        else:
            advice = (
                f"the grid (step about {step:.3g} nm here) does not resolve this response "
                f"(FWHM {scale:.3g} nm, nodal quadrature); use a grid with FWHM/step of at "
                "least 1.6 (3 recommended) or quadrature='projected'"
            )
        raise ResponseUndersampledError(f"{what}{where}: {advice}")

    def band_average(
        self,
        spectrum: Spectrum,
        *,
        quadrature: Quadrature = "auto",
        min_coverage: float = DEFAULT_MIN_COVERAGE,
    ) -> FloatArray:
        """Normalised band average ``∫ L R dλ / ∫ R dλ`` of ``spectrum``.

        Args:
            spectrum: values ``(..., n)`` in any unit.
            quadrature, min_coverage: as for :meth:`weights`.

        Returns:
            Shape ``(...)`` (a 0-d array for a 1-D spectrum), float64, in the spectrum's
            unit. NaN where the spectrum is NaN at a grid wavelength with positive weight.

        Raises:
            The errors of :meth:`weights`.
        """
        if not isinstance(spectrum, Spectrum):
            raise SpectralError(
                f"band_average takes a Spectrum, got {type(spectrum).__name__}; for arrays "
                "use BandSet([response], grid).apply(values)"
            )
        bands = BandSet([self], spectrum.grid, quadrature=quadrature, min_coverage=min_coverage)
        result: FloatArray = np.asarray(bands.apply(spectrum)[..., 0], dtype=np.float64)
        return result


# ---------------------------------------------------------------------- peaked responses


class _PeakedResponse(SpectralResponse):
    """``R(λ) = exp(-ln 2 |2 (λ - c) / FWHM|^p)``, cut where ``R < exp(-k^2/2)``.

    p = 2 is the Gaussian. Moments are closed forms in the regularised incomplete gamma
    function: with ``a = ln 2``, ``s = (m + 1) / p``,
    ``∫_0^y t^m R(c + t) dt = (FWHM/2)^(m+1) Γ(s) P(s, a (2y/FWHM)^p) / (p a^s)``.
    """

    __slots__ = ()

    centre_nm: float
    truncation_sigma: float

    @property
    @abstractmethod
    def order(self) -> float:
        """The exponent ``p`` (2 for a Gaussian)."""

    def _validate(self) -> None:
        centre = _finite_real("centre_nm", self.centre_nm)
        _in_range("centre_nm", centre, MIN_WAVELENGTH_NM, MAX_WAVELENGTH_NM)
        fwhm = _positive_finite("fwhm_nm", self.fwhm_nm)
        _in_range("fwhm_nm", fwhm, MIN_WAVELENGTH_NM, MAX_WAVELENGTH_NM)
        k = _real("truncation_sigma", self.truncation_sigma)
        if not math.isfinite(k) or not MIN_TRUNCATION_SIGMA <= k <= MAX_TRUNCATION_SIGMA:
            raise InvalidResponseError(
                f"truncation_sigma must be finite and between {MIN_TRUNCATION_SIGMA} and "
                f"{MAX_TRUNCATION_SIGMA}, got {self.truncation_sigma!r} (it must be >= "
                f"{MIN_TRUNCATION_SIGMA})"
            )
        object.__setattr__(self, "centre_nm", centre)
        object.__setattr__(self, "fwhm_nm", fwhm)
        object.__setattr__(self, "truncation_sigma", k)
        lo, hi = self.support_nm
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < centre < hi):
            raise InvalidResponseError(
                f"fwhm_nm {fwhm!r} at centre_nm {centre!r} gives a support "
                f"[{lo!r}, {hi!r}] nm that float64 cannot represent (too narrow for the centre "
                "wavelength, or too wide)"
            )

    @property
    def _half_width_nm(self) -> float:
        ratio = self.truncation_sigma**2 / (2.0 * _LN2)
        return 0.5 * self.fwhm_nm * math.pow(ratio, 1.0 / self.order)

    @property
    def support_nm(self) -> tuple[float, float]:
        half = self._half_width_nm
        return (self.centre_nm - half, self.centre_nm + half)

    @property
    def peak_response(self) -> float:
        return 1.0

    @property
    def _origin_nm(self) -> float:
        return self.centre_nm

    @property
    def centroid_nm(self) -> float:
        """Equal to ``centre_nm`` (symmetric response and truncation)."""
        return self.centre_nm

    def evaluate(self, wavelength_nm: ArrayLike) -> FloatArray:
        wl = as_float_array(wavelength_nm, name="wavelength_nm", error=InvalidResponseError)
        x = np.abs(wl - self.centre_nm)
        with np.errstate(over="ignore", under="ignore"):
            values = np.exp(-_LN2 * np.power(2.0 * x / self.fwhm_nm, self.order))
        result: FloatArray = np.where(x <= self._half_width_nm, values, 0.0)
        return result

    def _scale(self, m: int) -> tuple[float, float]:
        s = (m + 1) / self.order
        coefficient = (0.5 * self.fwhm_nm) ** (m + 1) * float(gamma(s)) / (self.order * _LN2**s)
        return s, coefficient

    def _moments(self, a: FloatArray, b: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        half = self._half_width_nm
        xa = np.clip(np.asarray(a, dtype=np.float64) - self.centre_nm, -half, half)
        xb = np.clip(np.asarray(b, dtype=np.float64) - self.centre_nm, -half, half)
        xb = np.maximum(xa, xb)
        ua = _LN2 * np.power(2.0 * np.abs(xa) / self.fwhm_nm, self.order)
        ub = _LN2 * np.power(2.0 * np.abs(xb) / self.fwhm_nm, self.order)
        tiny = np.maximum(ua, ub) < _SMALL_U
        straddle = (xa < 0.0) & (xb > 0.0)
        positive = xa >= 0.0
        out: list[FloatArray] = []
        for m in (0, 1, 2):
            s, coefficient = self._scale(m)
            pa, pb = gammainc(s, ua), gammainc(s, ub)
            qa, qb = gammaincc(s, ua), gammaincc(s, ub)
            sign = -1.0 if m % 2 else 1.0
            # One-sided intervals: use the upper function Q in the tail, where P ≈ 1 would
            # lose the difference to rounding.
            pos = np.where(pa < 0.5, pb - pa, qa - qb)
            neg = sign * np.where(pb < 0.5, pa - pb, qb - qa)
            across = pb + sign * pa
            general = coefficient * np.where(straddle, across, np.where(positive, pos, neg))
            # Where R = 1 to 1e-12 the integral is the leading term of its series.
            leading = (xb ** (m + 1) - xa ** (m + 1)) / (m + 1)
            out.append(np.where(tiny, leading, general))
        return out[0], out[1], out[2]

    @property
    def rms_width_nm(self) -> float:
        k2 = 0.5 * self.truncation_sigma**2
        s0, c0 = self._scale(0)
        s2, c2 = self._scale(2)
        return math.sqrt(c2 * float(gammainc(s2, k2)) / (c0 * float(gammainc(s0, k2))))


@dataclass(frozen=True, slots=True)
class GaussianResponse(_PeakedResponse):
    """A Gaussian response from its centre and FWHM, cut at ``± truncation_sigma sigma``.

    Equation::

        R(λ) = exp(-(λ - c)^2 / (2 sigma^2))   for |λ - c| <= k sigma,  else 0
        sigma = FWHM / (2 sqrt(2 ln 2)) ≈ FWHM / 2.354820

    The truncation keeps band integration local, so a NaN far from the band does not make
    it NaN; it removes ``erfc(k / sqrt 2)`` of the area (2.0e-9 for the default k = 6;
    k >= 4 is required). Use a grid step of at most FWHM/3 (nodal quadrature refuses
    FWHM/step below about 1.5, see :data:`RMS_WIDTH_TOLERANCE`). Moments are exact
    (error function closed forms); ``GaussianResponse(c, F)`` and
    ``SuperGaussianResponse(c, F, 2)`` are the same function.

    Args:
        centre_nm: centre wavelength ``c``, nm, finite.
        fwhm_nm: full width at half maximum, nm, finite, > 0.
        truncation_sigma: ``k``, finite, >= 4.

    Raises:
        InvalidResponseError: on any invalid argument.

    Reference: J. R. Schott, *Remote Sensing: The Image Chain Approach*, 2nd ed. (2007),
    for spectral response functions; the FWHM-sigma relation is standard.
    """

    centre_nm: float
    fwhm_nm: float
    truncation_sigma: float = DEFAULT_TRUNCATION_SIGMA

    def __post_init__(self) -> None:
        self._validate()

    @property
    def order(self) -> float:
        """2 (a Gaussian)."""
        return 2.0

    @property
    def sigma_nm(self) -> float:
        """Standard deviation ``sigma = FWHM / (2 sqrt(2 ln 2))``, nm (before truncation)."""
        return self.fwhm_nm / FWHM_PER_SIGMA

    def shifted(self, shift_nm: float) -> GaussianResponse:
        return GaussianResponse(
            self.centre_nm + _real("shift_nm", shift_nm), self.fwhm_nm, self.truncation_sigma
        )

    def __copy__(self) -> GaussianResponse:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> GaussianResponse:
        return self


@dataclass(frozen=True, slots=True)
class SuperGaussianResponse(_PeakedResponse):
    """A flat-topped (super-Gaussian) response from its centre, FWHM and order.

    Equation::

        R(λ) = exp(-ln 2 · |2 (λ - c) / FWHM|^p)      where R >= exp(-k^2/2),  else 0

    so ``R(c ± FWHM/2) = 1/2`` for every order ``p``; ``p = 2`` is exactly the Gaussian of
    that FWHM (with the same truncation), and higher orders are flat-topped with steeper
    edges (``p = 8`` stays within 0.3 % of a boxcar's band averages). Real multispectral
    bands are flat-topped: a Gaussian of the published width can bias wide-band averages by
    up to 17 %. Integrals and moments are exact closed forms in the regularised incomplete
    gamma function (scipy.special.gammainc, accurate to ~1e-15 relative).

    Edges get steeper with the order (10-90 % rise over about ``1.3 FWHM / p``), so the
    grid step must resolve them: refused by the guard when it does not.

    Args:
        centre_nm: centre wavelength ``c``, nm, finite.
        fwhm_nm: full width at half maximum, nm, finite, > 0.
        order: ``p``, 2 to 100.
        truncation_sigma: ``k``, finite, >= 4; the cut is where ``R`` falls below
            ``exp(-k^2/2)`` (``± k sigma`` for p = 2).

    Raises:
        InvalidResponseError: on any invalid argument.
    """

    centre_nm: float
    fwhm_nm: float
    order: float
    truncation_sigma: float = DEFAULT_TRUNCATION_SIGMA

    def __post_init__(self) -> None:
        order = _real("order", self.order)
        if not _MIN_ORDER <= order <= _MAX_ORDER:
            raise InvalidResponseError(
                f"order must be between {_MIN_ORDER} and {_MAX_ORDER}, got {self.order!r}"
            )
        object.__setattr__(self, "order", order)
        self._validate()

    def shifted(self, shift_nm: float) -> SuperGaussianResponse:
        return SuperGaussianResponse(
            self.centre_nm + _real("shift_nm", shift_nm),
            self.fwhm_nm,
            self.order,
            self.truncation_sigma,
        )

    def __copy__(self) -> SuperGaussianResponse:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> SuperGaussianResponse:
        return self


# ---------------------------------------------------------------------- tabulated


def _simpson(x0: FloatArray, x1: FloatArray, f: Callable[[FloatArray], FloatArray]) -> FloatArray:
    """Simpson's rule on each ``[x0, x1]``: exact for polynomials up to degree 3."""
    result: FloatArray = (x1 - x0) / 6.0 * (f(x0) + 4.0 * f(0.5 * (x0 + x1)) + f(x1))
    return result


@dataclass(frozen=True, slots=True)
class TabulatedResponse(SpectralResponse):
    """A response tabulated at wavelengths, linear between them and zero outside the table.

    Equation: ``R(λ)`` is the piecewise-linear interpolant of the table on
    ``[λ_0, λ_{n-1}]`` and 0 elsewhere. If the table does not end in zeros the response is
    cut off at its ends.

    Integrals and moments are exact for that piecewise-linear function (Simpson's rule on
    each table interval is exact for the cubic ``λ^2 R``). :attr:`fwhm_nm` is the distance
    between the outermost wavelengths where ``R`` crosses half its maximum (linear
    interpolation), or NaN if ``R`` is still at or above half maximum at an end of the
    table. The default quadrature for a table is ``"projected"`` (``"auto"``): the guard compares
    whole-band moments and can miss errors that cancel between parts of a band, so a table
    requested explicitly with ``"nodal"`` is not reliably protected against unresolved
    sub-structure;
    for the nodal rule the grid step must be no larger than the table's narrowest edge.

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
        wl = spec.wavelength_nm
        if wl[0] < MIN_WAVELENGTH_NM or wl[-1] > MAX_WAVELENGTH_NM:
            raise InvalidResponseError(
                f"tabulated wavelengths must lie between {MIN_WAVELENGTH_NM:g} and "
                f"{MAX_WAVELENGTH_NM:g} nm, got {wl[0]!r} to {wl[-1]!r}"
            )

    @classmethod
    def from_arrays(cls, wavelength_nm: ArrayLike, response: ArrayLike) -> TabulatedResponse:
        """Build from wavelengths (nm, a valid :class:`SpectralGrid`) and response values.

        Raises:
            InvalidResponseError: invalid wavelengths or values (including masked entries).
        """
        try:
            grid = SpectralGrid(wavelength_nm)
            spectrum = Spectrum(grid, response, Quantity.RESPONSE)
        except SpectralError as exc:
            raise InvalidResponseError(f"invalid tabulated response: {exc}") from exc
        return cls(spectrum)

    def _auto_rule(self) -> Rule:
        return "projected"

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

    @property
    def peak_response(self) -> float:
        return float(self.response.max())

    @property
    def _origin_nm(self) -> float:
        return 0.5 * (self.spectrum.grid.start_nm + self.spectrum.grid.stop_nm)

    def evaluate(self, wavelength_nm: ArrayLike) -> FloatArray:
        wl = as_float_array(wavelength_nm, name="wavelength_nm", error=InvalidResponseError)
        result = np.interp(wl, self.wavelength_nm, self.response, left=0.0, right=0.0)
        return np.asarray(result, dtype=np.float64)

    def _moments(self, a: FloatArray, b: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        x, y = self.wavelength_nm, self.response
        o = self._origin_nm

        def r(t: FloatArray) -> FloatArray:
            return np.asarray(np.interp(t, x, y), dtype=np.float64)

        out: list[FloatArray] = []
        for m in (0, 1, 2):

            def f(t: FloatArray, m: int = m) -> FloatArray:
                return (t - o) ** m * r(t)

            per_interval = _simpson(x[:-1], x[1:], f)
            cumulative = np.concatenate(([0.0], np.cumsum(per_interval)))

            def antiderivative(t: FloatArray, cumulative: FloatArray = cumulative) -> FloatArray:
                t = np.clip(t, x[0], x[-1])
                j = np.clip(np.searchsorted(x, t, side="right") - 1, 0, x.size - 2)
                return cumulative[j] + _simpson(x[j], t, f)

            lo = np.asarray(a, dtype=np.float64)
            hi = np.maximum(lo, np.asarray(b, dtype=np.float64))
            out.append(antiderivative(hi) - antiderivative(lo))
        return out[0], out[1], out[2]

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

    def __copy__(self) -> TabulatedResponse:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> TabulatedResponse:
        return self


# ---------------------------------------------------------------------- BandSet


def _rebuild_band_set(
    responses: tuple[SpectralResponse, ...],
    grid: SpectralGrid,
    quadrature: Quadrature,
    min_coverage: float,
) -> BandSet:
    """Unpickling entry point (the constructor takes keyword-only options)."""
    return BandSet(responses, grid, quadrature=quadrature, min_coverage=min_coverage)


class BandSet:
    """Many spectral responses compiled once into a band-averaging operator on one grid.

    The operator is a weight matrix ``Q`` of shape ``(n_bands, n)`` whose row ``b`` holds the
    band-average weights of response ``b`` (:meth:`SpectralResponse.weights`): non-negative,
    summing to 1. :meth:`apply` is a dense matrix product over the last axis, done in bounded
    chunks; float32 input stays float32. NaN follows the module's rule: a band is NaN if and
    only if the input is NaN where that band's weight is positive. A BandSet is immutable.

    Spectral smile is modelled by :meth:`shifted`, which returns a new band set with each
    band's centre moved by its own shift.

    Args:
        responses: a sequence of one or more spectral responses, in band order.
        grid: the wavelength grid the inputs will be on.
        quadrature: ``"auto"`` (default: nodal for Gaussian and super-Gaussian bands,
            projected for tabulated ones, so the rules may differ between bands),
            ``"nodal"`` or ``"projected"`` for every band. See the module docstring: no guard
            protects the projected rule.
        min_coverage: smallest acceptable coverage of each band by the grid (default 0.999).

    Raises:
        InvalidResponseError: no responses, a single response not in a sequence, an element
            that is not a SpectralResponse, or invalid options.
        InvalidGridError: ``grid`` is not a SpectralGrid.
        ResponseOutsideGridError, ResponseTruncatedError, ResponseUndersampledError: for any
            band (the message names it).
    """

    __slots__ = (
        "_centroid_nm",
        "_coverage",
        "_equivalent_width_nm",
        "_fwhm_nm",
        "_grid",
        "_min_coverage",
        "_operator",
        "_quadrature",
        "_responses",
        "_rules",
    )

    _centroid_nm: FloatArray
    _coverage: FloatArray
    _equivalent_width_nm: FloatArray
    _fwhm_nm: FloatArray
    _grid: SpectralGrid
    _min_coverage: float
    _operator: DenseWeights
    _quadrature: Quadrature
    _responses: tuple[SpectralResponse, ...]
    _rules: tuple[Rule, ...]

    def __init__(
        self,
        responses: Sequence[SpectralResponse],
        grid: SpectralGrid,
        *,
        quadrature: Quadrature = "auto",
        min_coverage: float = DEFAULT_MIN_COVERAGE,
    ) -> None:
        quad, min_cov = _check_options(quadrature, min_coverage)
        grid = require_grid("grid", grid)
        if isinstance(responses, SpectralResponse):
            raise InvalidResponseError(
                "responses must be a sequence of responses; for one band use "
                "BandSet([response], grid)"
            )
        try:
            resp = tuple(responses)
        except TypeError as exc:
            raise InvalidResponseError(
                f"responses must be a sequence of SpectralResponse, got {type(responses).__name__}"
            ) from exc
        if not resp:
            raise InvalidResponseError("a BandSet needs at least one response")
        for index, response in enumerate(resp):
            if not isinstance(response, SpectralResponse):
                raise InvalidResponseError(
                    f"responses[{index}] must be a SpectralResponse, got {type(response).__name__}"
                )
        matrix = np.empty((len(resp), grid.size), dtype=np.float64)
        coverage = np.empty(len(resp), dtype=np.float64)
        rules = tuple(response._resolve(quad) for response in resp)
        for band, (response, rule) in enumerate(zip(resp, rules, strict=True)):
            try:
                matrix[band], coverage[band] = response._weights_and_coverage(grid, rule, min_cov)
            except (
                ResponseOutsideGridError,
                ResponseTruncatedError,
                ResponseUndersampledError,
            ) as exc:
                raise type(exc)(f"band {band} ({response!r}): {exc}") from exc
        set_ = object.__setattr__
        set_(self, "_responses", resp)
        set_(self, "_grid", grid)
        set_(self, "_quadrature", quad)
        set_(self, "_rules", rules)
        set_(self, "_min_coverage", min_cov)
        set_(self, "_operator", DenseWeights(matrix))
        set_(self, "_coverage", frozen(coverage))
        set_(self, "_centroid_nm", frozen(matrix @ grid.wavelength_nm))
        set_(self, "_fwhm_nm", frozen([r.fwhm_nm for r in resp]))
        set_(self, "_equivalent_width_nm", frozen([r.equivalent_width_nm for r in resp]))

    @classmethod
    def from_gaussians(
        cls,
        grid: SpectralGrid,
        *,
        centre_nm: ArrayLike,
        fwhm_nm: ArrayLike,
        order: float = 2.0,
        truncation_sigma: float = DEFAULT_TRUNCATION_SIGMA,
        quadrature: Quadrature = "auto",
        min_coverage: float = DEFAULT_MIN_COVERAGE,
    ) -> BandSet:
        """Gaussian (``order=2``) or super-Gaussian (``order > 2``) bands from centres and
        FWHMs in nm; ``fwhm_nm`` may be a scalar. Everything after ``grid`` is keyword-only.

        Raises:
            InvalidResponseError: shapes that do not broadcast to 1-D, or invalid values.
        """
        centres = as_float_array(centre_nm, name="centre_nm", error=InvalidResponseError)
        widths = as_float_array(fwhm_nm, name="fwhm_nm", error=InvalidResponseError)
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
        p = _real("order", order)
        responses: list[SpectralResponse] = [
            GaussianResponse(float(c), float(w), truncation_sigma)
            if p == 2.0
            else SuperGaussianResponse(float(c), float(w), p, truncation_sigma)
            for c, w in zip(centres, widths, strict=True)
        ]
        return cls(responses, grid, quadrature=quadrature, min_coverage=min_coverage)

    # ------------------------------------------------------------------ properties

    @property
    def grid(self) -> SpectralGrid:
        """The wavelength grid of the inputs."""
        return self._grid

    @property
    def responses(self) -> tuple[SpectralResponse, ...]:
        """The responses, in band order."""
        return self._responses

    @property
    def quadrature(self) -> Quadrature:
        """The quadrature the caller asked for (``"auto"``, ``"nodal"`` or ``"projected"``)."""
        return self._quadrature

    @property
    def quadratures(self) -> tuple[Rule, ...]:
        """The rule actually used for each band (``"auto"`` resolved per response)."""
        return self._rules

    @property
    def min_coverage(self) -> float:
        """The coverage threshold every band passed."""
        return self._min_coverage

    @property
    def n_bands(self) -> int:
        """Number of bands."""
        return len(self._responses)

    def __len__(self) -> int:
        return self.n_bands

    @property
    def weights(self) -> FloatArray:
        """Weight matrix ``(n_bands, n)``, float64, read-only; rows are >= 0 and sum to 1."""
        return self._operator.matrix

    @property
    def coverage(self) -> FloatArray:
        """Per band, the fraction of the response's integral inside the grid's span,
        ``(n_bands,)``, read-only. Below 1 means the band was truncated at a grid end."""
        return self._coverage

    @property
    def centroid_nm(self) -> FloatArray:
        """Per band, the effective centre as realised on the grid, ``sum_i q_i λ_i``, nm."""
        return self._centroid_nm

    @property
    def fwhm_nm(self) -> FloatArray:
        """Per band, the response's FWHM, nm (NaN where a table does not define one)."""
        return self._fwhm_nm

    @property
    def equivalent_width_nm(self) -> FloatArray:
        """Per band, ``∫ R dλ / max R``, nm."""
        return self._equivalent_width_nm

    # ------------------------------------------------------------------ operations

    def apply(
        self,
        values: Spectrum | ArrayLike,
        *,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    ) -> NDArray[np.floating[Any]]:
        """Band averages of ``values``.

        Args:
            values: a :class:`Spectrum` on :attr:`grid`, or an array of shape ``(..., n)``
                of any real dtype and memory order (NaN or masked elements are missing;
                infinities are refused). Processed in chunks of at most 64 MiB.
            max_output_bytes: refuse inputs whose output would be larger than this many
                bytes (default 8 GiB); process larger cubes in tiles.

        Returns:
            Shape ``(..., n_bands)``, in the input's unit; native float32 for any 4-byte
            float input (either byte order), float64 otherwise.

        Raises:
            GridMismatchError: a spectrum on another grid (even one of the same size).
            SpectrumShapeError: trailing dimension not ``n``.
            InvalidSpectrumError: non-real or infinite values.
            OutputTooLargeError: the output would exceed ``max_output_bytes`` (checked
                before anything is allocated).
        """
        if isinstance(values, Spectrum):
            if values.grid != self._grid:
                raise GridMismatchError(
                    f"spectrum grid {values.grid!r} differs from the band set's grid "
                    f"{self._grid!r}; resample it first"
                )
            return self._operator.apply(values.values, max_output_bytes=max_output_bytes)
        return self._operator.apply(values, max_output_bytes=max_output_bytes)

    def shifted(self, shift_nm: ArrayLike) -> BandSet:
        """A band set with band ``b``'s response moved by ``shift_nm[b]`` nm (smile).

        The quadrature request and min_coverage are kept (``"auto"`` is resolved again per
        band; the multi-offset guard checks every band for sub-step shifts, so shifts of
        less than a grid step of a band set that was accepted do not raise for resolution).

        Args:
            shift_nm: a scalar (all bands) or shape ``(n_bands,)``, nm, finite.

        Raises:
            InvalidResponseError: wrong shape or non-finite shifts.
            ResponseOutsideGridError, ResponseTruncatedError, ResponseUndersampledError:
                a shifted band leaves (or is cut by) the grid, or moves off the positive
                wavelength axis.
        """
        shifts = as_float_array(shift_nm, name="shift_nm", error=InvalidResponseError)
        if shifts.ndim > 1 or (shifts.ndim == 1 and shifts.size != self.n_bands):
            raise InvalidResponseError(
                f"shift_nm must be a scalar or have shape ({self.n_bands},), got {shifts.shape}"
            )
        if not np.isfinite(shifts).all():
            raise InvalidResponseError("shift_nm must be finite")
        per_band = np.broadcast_to(shifts, (self.n_bands,))
        moved: list[SpectralResponse] = []
        for band, (response, shift) in enumerate(zip(self._responses, per_band, strict=True)):
            try:
                moved.append(response.shifted(float(shift)))
            except InvalidResponseError as exc:
                raise ResponseOutsideGridError(
                    f"band {band} shifted by {float(shift)!r} nm cannot be represented on the "
                    f"grid: {exc}"
                ) from exc
        return BandSet(
            moved, self._grid, quadrature=self._quadrature, min_coverage=self._min_coverage
        )

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        return (
            _rebuild_band_set,
            (self._responses, self._grid, self._quadrature, self._min_coverage),
        )

    def _key(self) -> tuple[Any, ...]:
        return (self._responses, self._grid, self._quadrature, self._min_coverage)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BandSet):
            return NotImplemented
        return self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"BandSet is immutable; cannot set {name!r}")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"BandSet is immutable; cannot delete {name!r}")

    def __copy__(self) -> BandSet:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> BandSet:
        return self

    def __repr__(self) -> str:
        return (
            f"BandSet(n_bands={self.n_bands}, quadrature={self._quadrature!r}, grid={self._grid!r})"
        )
