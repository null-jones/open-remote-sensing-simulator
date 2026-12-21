"""Tabulated sky shapes: the angular basis of the multiple-scattering backend.

**Table format** (the render backend relies on it). A shape is a table ``radiance[i][k]`` of
13 zenith by 36 azimuth bins, dimensionless and >= 0, constant within a bin:

* zenith bin ``i`` covers ``[SKY_ZENITH_EDGES_DEG[i], SKY_ZENITH_EDGES_DEG[i + 1])`` degrees of
  the direction the light comes *from* (the last bin includes 90); the bins narrow towards the
  horizon;
* azimuth bin ``k`` is centred ``10 k`` degrees clockwise from the sun's azimuth and is 10
  degrees wide: it covers ``[10 k - 5, 10 k + 5)`` of ``azimuth - solar_azimuth_deg``, modulo
  360, so bin 0 faces the sun and bin 18 faces away.

A renderer that accumulates, per pixel, the response ``H[i][k]`` to unit radiance from each bin
(cosine weight and visibility included) gets the response to any shape as
``sum_ik radiance[i][k] H[i][k]``; :func:`sky_bin_indices` gives the bin of a direction. Every
shape a backend produces is scaled to ``horizontal_irradiance_factor = pi``, like the isotropic
one, and is symmetric about the sun's vertical plane.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orss.atmosphere._common import real_scalar
from orss.atmosphere.model import SkyBasis, register_sky_basis
from orss.errors import InvalidGeometryError, InvalidSkyBasisSpecError

__all__ = [
    "SKY_AZIMUTH_BINS",
    "SKY_ZENITH_EDGES_DEG",
    "TabulatedSky",
    "sky_bin_indices",
    "sky_bin_irradiance_factors",
]

FloatArray = NDArray[np.float64]

#: Edges of the zenith bins, degrees, narrow near the horizon.
SKY_ZENITH_EDGES_DEG: tuple[float, ...] = (
    0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 68.0, 74.0, 79.0, 83.0, 86.0, 88.0, 90.0,
)  # fmt: skip
#: Number of azimuth bins (each ``360 / SKY_AZIMUTH_BINS`` degrees wide).
SKY_AZIMUTH_BINS = 36
_SHAPE = (len(SKY_ZENITH_EDGES_DEG) - 1, SKY_AZIMUTH_BINS)
_AZIMUTH_WIDTH_DEG = 360.0 / SKY_AZIMUTH_BINS


def sky_bin_indices(
    zenith_deg: ArrayLike, azimuth_deg: ArrayLike, solar_azimuth_deg: float
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """The zenith and azimuth bin of each direction (arguments broadcast).

    Args:
        zenith_deg: zenith angle the light comes from, degrees, finite, in [0, 90].
        azimuth_deg: its azimuth, degrees clockwise from north, finite.
        solar_azimuth_deg: azimuth towards the sun, degrees.

    Raises:
        InvalidGeometryError: a zenith outside [0, 90] or a non-finite angle.
    """
    zenith = np.asarray(zenith_deg, dtype=np.float64)
    azimuth = np.asarray(azimuth_deg, dtype=np.float64)
    if not (np.isfinite(zenith).all() and np.isfinite(azimuth).all()):
        raise InvalidGeometryError("zenith_deg and azimuth_deg must be finite")
    if ((zenith < 0.0) | (zenith > 90.0)).any():
        raise InvalidGeometryError("zenith_deg must be in [0, 90] for an upper-hemisphere basis")
    zenith, azimuth = np.broadcast_arrays(zenith, azimuth)
    i = np.clip(np.searchsorted(SKY_ZENITH_EDGES_DEG, zenith, side="right") - 1, 0, _SHAPE[0] - 1)
    turned = np.mod(azimuth - solar_azimuth_deg + 0.5 * _AZIMUTH_WIDTH_DEG, 360.0)
    k = np.floor(turned / _AZIMUTH_WIDTH_DEG).astype(np.int64) % SKY_AZIMUTH_BINS
    return np.asarray(i, dtype=np.int64), np.asarray(k, dtype=np.int64)


def sky_bin_irradiance_factors() -> FloatArray:
    """``integral over each bin of cos(zenith) d(omega)``, sr, shape ``(13, 36)``; sums to pi."""
    cos2 = np.cos(np.radians(SKY_ZENITH_EDGES_DEG)) ** 2
    per_ring = 0.5 * (cos2[:-1] - cos2[1:]) * math.radians(_AZIMUTH_WIDTH_DEG)
    return np.repeat(per_ring[:, np.newaxis], SKY_AZIMUTH_BINS, axis=1)


@dataclass(frozen=True, slots=True)
class TabulatedSky:
    """One tabulated sky shape (format in the module docstring), registered as
    ``"tabulated-sky"``.

    Attributes:
        solar_azimuth_deg: azimuth towards the sun, degrees, in [0, 360): the origin of the
            table's azimuth.
        radiance: 13 rows (zenith) of 36 values (azimuth from the sun), finite and >= 0.

    Raises:
        InvalidSkyBasisSpecError: a table of the wrong shape or with a value out of range.
    """

    solar_azimuth_deg: float
    radiance: tuple[tuple[float, ...], ...]

    def __post_init__(self) -> None:
        azimuth = real_scalar(
            "solar_azimuth_deg",
            self.solar_azimuth_deg,
            lo=0.0,
            hi=360.0,
            lo_inclusive=True,
            hi_inclusive=False,
            error=InvalidSkyBasisSpecError,
        )
        try:
            table = np.array(self.radiance, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise InvalidSkyBasisSpecError(f"radiance must be a table of numbers: {exc}") from exc
        if table.shape != _SHAPE or not (np.isfinite(table).all() and (table >= 0.0).all()):
            raise InvalidSkyBasisSpecError(
                f"radiance must be {_SHAPE[0]} rows of {_SHAPE[1]} finite values >= 0"
            )
        object.__setattr__(self, "solar_azimuth_deg", azimuth)
        object.__setattr__(self, "radiance", tuple(tuple(row) for row in table.tolist()))

    @property
    def name(self) -> str:
        """``"tabulated-sky"``."""
        return "tabulated-sky"

    @property
    def table(self) -> FloatArray:
        """``radiance`` as an array, shape ``(13, 36)``."""
        return np.array(self.radiance, dtype=np.float64)

    @property
    def horizontal_irradiance_factor(self) -> float:
        """``integral over the upper hemisphere of shape * cos(zenith)``, sr (exact)."""
        return float(np.sum(self.table * sky_bin_irradiance_factors()))

    def to_spec(self) -> dict[str, Any]:
        """``solar_azimuth_deg``, ``zenith_edges_deg`` and the ``radiance`` rows."""
        return {
            "solar_azimuth_deg": self.solar_azimuth_deg,
            "zenith_edges_deg": list(SKY_ZENITH_EDGES_DEG),
            "radiance": [list(row) for row in self.radiance],
        }

    def evaluate(self, zenith_deg: ArrayLike, azimuth_deg: ArrayLike) -> FloatArray:
        """The value of the bin holding each direction (arguments broadcast).

        Raises:
            InvalidGeometryError: as :func:`sky_bin_indices`.
        """
        i, k = sky_bin_indices(zenith_deg, azimuth_deg, self.solar_azimuth_deg)
        return np.asarray(self.table[i, k], dtype=np.float64)


def _factory(spec: dict[str, Any]) -> SkyBasis:
    if set(spec) != {"solar_azimuth_deg", "zenith_edges_deg", "radiance"} or spec[
        "zenith_edges_deg"
    ] != list(SKY_ZENITH_EDGES_DEG):
        raise InvalidSkyBasisSpecError(
            "a tabulated-sky spec has solar_azimuth_deg, radiance and zenith_edges_deg = "
            f"{list(SKY_ZENITH_EDGES_DEG)}"
        )
    return TabulatedSky(spec["solar_azimuth_deg"], spec["radiance"])


register_sky_basis("tabulated-sky", _factory)
