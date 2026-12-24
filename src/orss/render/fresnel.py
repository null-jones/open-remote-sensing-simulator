"""Fresnel reflectance of smooth interfaces and thin panes, and the angle nodes of ADR-0004.

The refractive index is ``m = n + i k`` relative to the air the light comes from, ``k >= 0``.
Light is unpolarised: the ``s`` and ``p`` reflectances are computed apart and averaged. See
``docs/science/physics/optics.md`` for derivations.

**Angle nodes.** Path histories need spectra that do not depend on direction, so a reflectance
``F(cos, wavelength)`` is tabulated at :data:`ANGLE_NODES` fixed cosines, ``(i / 23) ** 2.5``,
and read linearly in ``cos`` between two of them. :func:`node_weights` gives the two nodes'
weights, which do not depend on wavelength.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orss.errors import RenderError

__all__ = [
    "ANGLE_NODES",
    "MAX_PANE_K",
    "fresnel_reflectance",
    "node_cosines",
    "node_reflectance",
    "node_slab",
    "node_weights",
    "slab_reflectance_transmittance",
]

FloatArray = NDArray[np.float64]

ANGLE_NODES = 24
_NODE_EXPONENT = 2.5
#: Largest absorption index of a pane: its faces reflect as if ``k`` were 0 (error of order k^2).
MAX_PANE_K = 0.01


def _cosines(cos_incidence: ArrayLike) -> FloatArray:
    c = np.asarray(cos_incidence, np.float64)
    if not np.all((c >= 0) & (c <= 1)):  # also refuses NaN
        raise RenderError("cos_incidence must lie in [0, 1]")
    return c


def _check_index(n: FloatArray, k: FloatArray) -> None:
    """NaN (missing data) passes and gives NaN."""
    if np.any(n <= 0) or np.any(k < 0) or np.any(np.isinf(n)) or np.any(np.isinf(k)):
        raise RenderError("a refractive index needs n > 0 and k >= 0, both finite")


def _polarised(c: FloatArray, n: FloatArray, k: FloatArray) -> tuple[FloatArray, FloatArray]:
    """``(R_s, R_p)`` of one interface."""
    m2 = (n + 1j * k) ** 2
    with np.errstate(invalid="ignore"):  # NaN in, NaN out: Windows warns of it
        g = np.sqrt(m2 - 1.0 + c * c)  # m cos(transmission angle), principal branch
    out = []
    for a in (c.astype(np.complex128), m2 * c):
        denominator = a + g
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.where(denominator == 0, 0.0, (a - g) / denominator)  # 0/0: no interface
        out.append(np.minimum(np.abs(r) ** 2, 1.0))
    return out[0], out[1]


def fresnel_reflectance(cos_incidence: ArrayLike, n: ArrayLike, k: ArrayLike = 0.0) -> FloatArray:
    """Unpolarised reflectance of a smooth interface from air.

    ``R = (|r_s|^2 + |r_p|^2) / 2`` with ``r_s = (c - g) / (c + g)``,
    ``r_p = (m^2 c - g) / (m^2 c + g)``, ``g = sqrt(m^2 - 1 + c^2)``, ``m = n + i k``
    (Born and Wolf, Principles of Optics, 7th ed., sec. 1.5 and 14.2).

    Args:
        cos_incidence: cosine of the angle of incidence, [0, 1] (1 is head-on).
        n: real refractive index relative to air, > 0, dimensionless; NaN is missing.
        k: absorption index, >= 0, dimensionless; NaN is missing.

    Returns:
        Reflectance, fraction, of the broadcast shape of the arguments; NaN where ``n`` or
        ``k`` is missing.
    """
    c = _cosines(cos_incidence)
    n_, k_ = np.asarray(n, np.float64), np.asarray(k, np.float64)
    _check_index(n_, k_)
    r_s, r_p = _polarised(c, n_, k_)
    out: FloatArray = 0.5 * (r_s + r_p)
    return out


def slab_reflectance_transmittance(
    cos_incidence: ArrayLike,
    wavelength_nm: ArrayLike,
    n: ArrayLike,
    k: ArrayLike,
    thickness_mm: float,
) -> tuple[FloatArray, FloatArray]:
    """Reflectance and transmittance of a flat pane in air, unpolarised.

    Incoherent sum of the reflections between its two faces, per polarisation, then averaged:
    ``R = r + r (1 - r)^2 t^2 / (1 - r^2 t^2)``, ``T = (1 - r)^2 t / (1 - r^2 t^2)``, with
    ``r`` the reflectance of one face (from ``n`` alone) and
    ``t = exp(-4 pi k d / (wavelength cos_t))``, ``cos_t = sqrt(1 - (1 - c^2) / n^2)``
    (Hecht, Optics, 5th ed., sec. 4.6 and 9.7; Beer-Lambert absorption).

    Valid for panes much thicker than the coherence length (no thin-film fringes; millimetres
    in sunlight) and weakly absorbing, ``k <= 0.01``.

    Args:
        cos_incidence: cosine of the angle of incidence, [0, 1].
        wavelength_nm: wavelength in air, nm, > 0.
        n: real refractive index of the pane, >= 1, dimensionless; NaN is missing.
        k: absorption index, [0, 0.01], dimensionless; NaN is missing.
        thickness_mm: thickness of the pane, mm, >= 0.

    Returns:
        ``(R, T)``, fractions, of the broadcast shape; ``1 - R - T`` is absorbed.
    """
    c = _cosines(cos_incidence)
    wavelength = np.asarray(wavelength_nm, np.float64)
    n_, k_ = np.asarray(n, np.float64), np.asarray(k, np.float64)
    _check_index(n_, k_)
    if np.any(n_ < 1) or np.any(k_ > MAX_PANE_K):
        raise RenderError(f"a pane needs n >= 1 and k <= {MAX_PANE_K}")
    if not np.all(wavelength > 0):
        raise RenderError("wavelength_nm must be positive")
    if not (np.isfinite(thickness_mm) and thickness_mm >= 0):
        raise RenderError("thickness_mm must be finite and not negative")
    with np.errstate(invalid="ignore", divide="ignore"):
        cos_t = np.sqrt(np.maximum(1.0 - (1.0 - c * c) / (n_ * n_), 0.0))
        # n = 1 at grazing gives cos_t = 0: an endless path
        depth = np.where(
            k_ * thickness_mm == 0, 0.0, k_ * thickness_mm * 1e6 / (wavelength * cos_t)
        )
        through = np.exp(-4.0 * np.pi * depth)
    through = np.where(np.isnan(k_) | np.isnan(wavelength), np.nan, through)
    reflected, transmitted = [], []
    for r in _polarised(c, n_, np.zeros_like(n_)):
        with np.errstate(invalid="ignore", divide="ignore"):
            bounce = 1.0 - (r * through) ** 2
            big_t = np.where(r >= 1, 0.0, (1 - r) ** 2 * through / bounce)
            big_r = np.where(r >= 1, 1.0, r + r * through * big_t)
        missing = np.isnan(through) | np.isnan(r)
        reflected.append(np.where(missing, np.nan, big_r))
        transmitted.append(np.where(missing, np.nan, big_t))
    out_r: FloatArray = 0.5 * (reflected[0] + reflected[1])
    out_t: FloatArray = 0.5 * (transmitted[0] + transmitted[1])
    return out_r, out_t


def node_cosines() -> FloatArray:
    """The cosines of the angle nodes, ascending from 0 (grazing) to 1 (head-on)."""
    out: FloatArray = (np.arange(ANGLE_NODES) / (ANGLE_NODES - 1)) ** _NODE_EXPONENT
    return out


def node_weights(cos_incidence: ArrayLike) -> tuple[NDArray[np.int64], FloatArray]:
    """``(lower, t)``: a value at ``cos`` is ``(1 - t) F[lower] + t F[lower + 1]``.

    ``lower`` lies in [0, 22] and ``t`` in [0, 1]; neither depends on wavelength. Arguments
    outside [0, 1] are refused: clip rounding errors before calling.
    """
    c = _cosines(cos_incidence)
    nodes = node_cosines()
    lower = np.clip(np.searchsorted(nodes, c, side="right") - 1, 0, ANGLE_NODES - 2)
    t = (c - nodes[lower]) / (nodes[lower + 1] - nodes[lower])
    return lower.astype(np.int64), np.clip(t, 0.0, 1.0)


def _spectra(*values: ArrayLike) -> list[FloatArray]:
    out = [np.asarray(v, np.float64) for v in np.broadcast_arrays(*map(np.atleast_1d, values))]
    if out[0].ndim != 1:
        raise RenderError("n, k and wavelength_nm must be numbers or one-dimensional arrays")
    return out


def node_reflectance(n: ArrayLike, k: ArrayLike) -> FloatArray:
    """``(24, wavelengths)``: :func:`fresnel_reflectance` of ``n``, ``k`` at every node."""
    n_, k_ = _spectra(n, k)
    return fresnel_reflectance(node_cosines()[:, None], n_, k_)


def node_slab(
    wavelength_nm: ArrayLike, n: ArrayLike, k: ArrayLike, thickness_mm: float
) -> tuple[FloatArray, FloatArray]:
    """``(R, T)``, each ``(24, wavelengths)``, of a pane at every node."""
    w, n_, k_ = _spectra(wavelength_nm, n, k)
    return slab_reflectance_transmittance(node_cosines()[:, None], w, n_, k_, thickness_mm)
