"""Sun-relative sky shapes: the angular basis of the multiple-scattering backend.

Each shape is ``radial(mu) * angular(Psi)`` with ``mu = cos(zenith)`` of the direction the light
comes from and ``Psi`` the angle between that direction and the sun::

    cos(Psi) = mu mu0 + sin(z) sin(z0) cos(a - a0)

========== ==================== ==========  =============================================
radial     value                angular     value
========== ==================== ==========  =============================================
flat       1                    none        1
horizon    1.25 / (mu + 0.25)   dipole      1 + cos(Psi)
grazing    1.02 / (mu + 0.02)   aureole     Henyey-Greenstein ``P(Psi; g)``, normalised
low        (1 - mu)^4                       to a mean of 1 over the sphere
========== ==================== ==========  =============================================

All shapes are dimensionless and non-negative, so non-negative coefficients always give a
physical sky. ``docs/physics/atmosphere.md`` states how well six of them represent the sky.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orss.atmosphere._common import real_scalar
from orss.atmosphere.analytic import _azimuth_mean_phases, _graded_gauss_legendre
from orss.atmosphere.model import SkyBasis, register_sky_basis
from orss.errors import InvalidGeometryError, InvalidSkyBasisSpecError

__all__ = ["SunSkyShape"]

FloatArray = NDArray[np.float64]

# radial name -> (offset a of (1 + a) / (mu + a)); "flat" and "low" are not of that form
_OFFSETS = {"horizon": 0.25, "grazing": 0.02}
RADIAL_NAMES = ("flat", "horizon", "grazing", "low")
ANGULAR_NAMES = ("none", "dipole", "aureole")


def _radial(name: str, mu: FloatArray) -> FloatArray:
    if name == "flat":
        return np.ones_like(mu)
    if name == "low":
        result: FloatArray = (1.0 - mu) ** 4
        return result
    offset = _OFFSETS[name]
    return (1.0 + offset) / (mu + offset)


@dataclass(frozen=True, slots=True)
class SunSkyShape:
    """One sun-relative sky shape (see the module docstring), registered as ``"sun-sky"``.

    Attributes:
        radial: ``"flat"``, ``"horizon"``, ``"grazing"`` or ``"low"``.
        angular: ``"none"``, ``"dipole"`` or ``"aureole"``.
        solar_zenith_deg: ``z0``, degrees, in [0, 90).
        solar_azimuth_deg: ``a0``, degrees clockwise from north, towards the sun, in [0, 360).
        asymmetry: Henyey-Greenstein ``g`` of the aureole, in (-1, 1); unused (keep 0) for the
            other angular shapes.

    Raises:
        InvalidSkyBasisSpecError: an unknown name or a number outside its range.
    """

    radial: str
    angular: str
    solar_zenith_deg: float
    solar_azimuth_deg: float
    asymmetry: float = 0.0

    def __post_init__(self) -> None:
        if self.radial not in RADIAL_NAMES or self.angular not in ANGULAR_NAMES:
            raise InvalidSkyBasisSpecError(
                f"radial must be one of {RADIAL_NAMES} and angular one of {ANGULAR_NAMES}, got "
                f"{self.radial!r} and {self.angular!r}"
            )
        for name, lo, hi, lo_inclusive in (
            ("solar_zenith_deg", 0.0, 90.0, True),
            ("solar_azimuth_deg", 0.0, 360.0, True),
            ("asymmetry", -1.0, 1.0, False),
        ):
            value = real_scalar(
                name,
                getattr(self, name),
                lo=lo,
                hi=hi,
                lo_inclusive=lo_inclusive,
                hi_inclusive=False,
                error=InvalidSkyBasisSpecError,
            )
            object.__setattr__(self, name, value)

    @property
    def name(self) -> str:
        """``"sun-sky"``."""
        return "sun-sky"

    def to_spec(self) -> dict[str, Any]:
        """The five fields."""
        return asdict(self)

    def evaluate(self, zenith_deg: ArrayLike, azimuth_deg: ArrayLike) -> FloatArray:
        """The shape in the given directions (degrees; zenith in [0, 90]); arguments broadcast.

        Raises:
            InvalidGeometryError: a zenith outside [0, 90] or a non-finite angle.
        """
        zenith = np.asarray(zenith_deg, dtype=np.float64)
        azimuth = np.asarray(azimuth_deg, dtype=np.float64)
        if not (np.isfinite(zenith).all() and np.isfinite(azimuth).all()):
            raise InvalidGeometryError("zenith_deg and azimuth_deg must be finite")
        if ((zenith < 0.0) | (zenith > 90.0)).any():
            raise InvalidGeometryError(
                "zenith_deg must be in [0, 90] for an upper-hemisphere basis"
            )
        zenith, azimuth = np.broadcast_arrays(zenith, azimuth)
        mu = np.clip(np.cos(np.radians(zenith)), 0.0, 1.0)
        z0 = math.radians(self.solar_zenith_deg)
        cos_psi = mu * math.cos(z0) + np.sin(np.radians(zenith)) * math.sin(z0) * np.cos(
            np.radians(azimuth - self.solar_azimuth_deg)
        )
        values = _radial(self.radial, mu)
        if self.angular == "dipole":
            values = values * np.maximum(1.0 + cos_psi, 0.0)
        elif self.angular == "aureole":
            g = self.asymmetry
            values = values * (1.0 - g * g) / (1.0 + g * g - 2.0 * g * cos_psi) ** 1.5
        result: FloatArray = np.asarray(values, dtype=np.float64)
        return result

    @property
    def horizontal_irradiance_factor(self) -> float:
        """``integral over the upper hemisphere of shape * cos(zenith)``, sr.

        The azimuth integral is exact (an elliptic integral for the aureole); the zenith
        integral is Gauss-Legendre on panels graded towards the horizon and the sun.
        """
        z0 = math.radians(self.solar_zenith_deg)
        mu, weights = _graded_gauss_legendre(math.cos(z0), 12, 20)
        if self.angular == "aureole":
            sin_mu = np.sqrt(np.clip(1.0 - mu * mu, 0.0, None))
            _, mean = _azimuth_mean_phases(mu * math.cos(z0), sin_mu * math.sin(z0), self.asymmetry)
        elif self.angular == "dipole":
            mean = 1.0 + mu * math.cos(z0)
        else:
            mean = np.ones_like(mu)
        return float(2.0 * math.pi * np.sum(weights * mu * _radial(self.radial, mu) * mean))


def _factory(spec: dict[str, Any]) -> SkyBasis:
    return SunSkyShape(**spec)


register_sky_basis("sun-sky", _factory)
