"""The transverse Mercator projection of an ellipsoid, by Krüger's series to sixth order.

The series and the closed forms for convergence and scale are those of C. F. F. Karney,
"Transverse Mercator with an accuracy of a few nanometers", J. Geodesy 85, 475-485 (2011),
arXiv:1002.1417 (equations 7-9, 11, 12, 17-21, 23-26, 35, 36). Karney states errors below
5 nm within 3900 km of the central meridian; points further off are refused.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike

from orss.errors import OutsideProjectionError
from orss.geo._values import FloatArray, broadcast, finite, scalar, wrap_longitude_deg

MAX_EASTING_OFFSET_M = 3.9e6
"""Largest distance from the central meridian, before the scale factor, that is projected."""

#: coefficients of n, n^2, ... n^6 in alpha_1 to alpha_6 (forward)
_ALPHA = (
    (1 / 2, -2 / 3, 5 / 16, 41 / 180, -127 / 288, 7891 / 37800),
    (0.0, 13 / 48, -3 / 5, 557 / 1440, 281 / 630, -1983433 / 1935360),
    (0.0, 0.0, 61 / 240, -103 / 140, 15061 / 26880, 167603 / 181440),
    (0.0, 0.0, 0.0, 49561 / 161280, -179 / 168, 6601661 / 7257600),
    (0.0, 0.0, 0.0, 0.0, 34729 / 80640, -3418889 / 1995840),
    (0.0, 0.0, 0.0, 0.0, 0.0, 212378941 / 319334400),
)
#: the same for beta_1 to beta_6 (inverse)
_BETA = (
    (1 / 2, -2 / 3, 37 / 96, -1 / 360, -81 / 512, 96199 / 604800),
    (0.0, 1 / 48, 1 / 15, -437 / 1440, 46 / 105, -1118711 / 3870720),
    (0.0, 0.0, 17 / 480, -37 / 840, -209 / 4480, 5569 / 90720),
    (0.0, 0.0, 0.0, 4397 / 161280, -11 / 504, -830251 / 7257600),
    (0.0, 0.0, 0.0, 0.0, 4583 / 161280, -108847 / 3991680),
    (0.0, 0.0, 0.0, 0.0, 0.0, 20648693 / 638668800),
)
#: Newton steps from conformal to geodetic latitude; two reach float64, the rest are margin
_NEWTON_STEPS = 5


@dataclass(frozen=True, slots=True)
class Ellipsoid:
    """An ellipsoid of revolution.

    Attributes:
        semi_major_axis_m: equatorial radius ``a``, metres, > 0.
        flattening: ``f = (a - b) / a``, dimensionless, in [0, 0.01]; 0 is a sphere. The
            series is meant for the Earth, whose flattening is about 1/298.
    """

    semi_major_axis_m: float
    flattening: float

    def __post_init__(self) -> None:
        a = scalar("semi_major_axis_m", self.semi_major_axis_m, 1.0, 1e9)
        object.__setattr__(self, "semi_major_axis_m", a)
        object.__setattr__(self, "flattening", scalar("flattening", self.flattening, 0.0, 0.01))

    @property
    def eccentricity(self) -> float:
        """First eccentricity ``e = sqrt(f (2 - f))``, dimensionless."""
        return math.sqrt(self.flattening * (2.0 - self.flattening))


#: World Geodetic System 1984 (NIMA TR8350.2: a and 1/f are defining values)
WGS84 = Ellipsoid(6378137.0, 1.0 / 298.257223563)
#: Geodetic Reference System 1980, used by NAD83 and ETRS89 (Moritz, J. Geodesy 74, 2000)
GRS80 = Ellipsoid(6378137.0, 1.0 / 298.257222101)


@dataclass(frozen=True)
class TransverseMercator:
    """A transverse Mercator projection.

    Easting is ``FE + k0 A eta`` and northing ``FN + k0 A (xi - xi_0)``, where ``(xi, eta)``
    is Krüger's series applied to the transverse Mercator coordinates of the conformal
    sphere, ``A`` the rectifying radius and ``xi_0`` the value of ``xi`` on the central
    meridian at the latitude of origin (Karney 2011, equations 7-12 and 14).

    Every method broadcasts its two arguments and returns float64 (a NumPy scalar for two
    scalars). Valid to :data:`MAX_EASTING_OFFSET_M` from the central meridian, on either
    side of a pole.

    Attributes:
        central_meridian_deg: longitude of the central meridian, in [-180, 360].
        latitude_of_origin_deg: latitude whose point on the central meridian has northing
            ``false_northing_m``, in [-90, 90].
        scale_factor: ``k0``, the scale on the central meridian, in [0.5, 2].
        false_easting_m: easting of the central meridian, metres.
        false_northing_m: northing of the latitude of origin, metres.
        ellipsoid: the ellipsoid of the latitudes and longitudes.

    Raises:
        InvalidGeoValueError: a parameter outside its range.
    """

    central_meridian_deg: float
    latitude_of_origin_deg: float = 0.0
    scale_factor: float = 1.0
    false_easting_m: float = 0.0
    false_northing_m: float = 0.0
    ellipsoid: Ellipsoid = WGS84
    _alpha: FloatArray = field(init=False, repr=False, compare=False)
    _beta: FloatArray = field(init=False, repr=False, compare=False)
    _radius_m: float = field(init=False, repr=False, compare=False)
    _xi_origin: float = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        for name, lo, hi in (
            ("central_meridian_deg", -180.0, 360.0),
            ("latitude_of_origin_deg", -90.0, 90.0),
            ("scale_factor", 0.5, 2.0),
            ("false_easting_m", -1e8, 1e8),
            ("false_northing_m", -1e8, 1e8),
        ):
            object.__setattr__(self, name, scalar(name, getattr(self, name), lo, hi))
        f = self.ellipsoid.flattening
        n = f / (2.0 - f)
        powers = n ** np.arange(1, 7)
        object.__setattr__(self, "_alpha", np.array(_ALPHA) @ powers)
        object.__setattr__(self, "_beta", np.array(_BETA) @ powers)
        series = 1.0 + n**2 / 4.0 + n**4 / 64.0 + n**6 / 256.0
        radius = self.ellipsoid.semi_major_axis_m / (1.0 + n) * series
        object.__setattr__(self, "_radius_m", radius)
        tau = np.tan(np.radians(self.latitude_of_origin_deg))
        xi_sphere = np.arctan(self._conformal_tangent(tau))
        order = 2.0 * np.arange(1, 7)
        xi_origin = xi_sphere + np.sum(self._alpha * np.sin(order * xi_sphere))
        object.__setattr__(self, "_xi_origin", float(xi_origin))

    def forward(
        self, latitude_deg: ArrayLike, longitude_deg: ArrayLike
    ) -> tuple[FloatArray, FloatArray]:
        """``(easting_m, northing_m)`` of geodetic latitudes and longitudes.

        Args:
            latitude_deg: in [-90, 90].
            longitude_deg: in [-180, 360].

        Raises:
            InvalidGeoValueError: an argument outside its range.
            OutsideProjectionError: a point too far from the central meridian.
        """
        _, _, _, xi_s, eta_s = self._sphere(latitude_deg, longitude_deg)
        angle = 2.0 * np.arange(1, 7)
        a, b = xi_s[..., None] * angle, eta_s[..., None] * angle
        xi = xi_s + np.sum(self._alpha * np.sin(a) * np.cosh(b), axis=-1)
        eta = eta_s + np.sum(self._alpha * np.cos(a) * np.sinh(b), axis=-1)
        scale_m = self.scale_factor * self._radius_m
        easting = self.false_easting_m + scale_m * eta
        northing = self.false_northing_m + scale_m * (xi - self._xi_origin)
        return easting[()], northing[()]

    def inverse(self, easting_m: ArrayLike, northing_m: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """``(latitude_deg, longitude_deg)``, longitude in [-180, 180).

        Args:
            easting_m: metres, finite.
            northing_m: metres, finite; at most half a meridian from the equator.

        Raises:
            InvalidGeoValueError: an argument that is not a finite number.
            OutsideProjectionError: a point too far from the central meridian, or a northing
                beyond the far side of the Earth.
        """
        easting, northing = broadcast(
            "easting_m",
            finite("easting_m", easting_m),
            "northing_m",
            finite("northing_m", northing_m),
        )
        scale_m = self.scale_factor * self._radius_m
        eta = (easting - self.false_easting_m) / scale_m
        xi = (northing - self.false_northing_m) / scale_m + self._xi_origin
        if np.any(np.abs(eta) * self._radius_m > MAX_EASTING_OFFSET_M):
            raise OutsideProjectionError(
                "easting_m",
                f"is more than {MAX_EASTING_OFFSET_M:g} m from the central meridian",
            )
        if np.any(np.abs(xi) > math.pi):
            raise OutsideProjectionError("northing_m", "is more than half way round the Earth")
        angle = 2.0 * np.arange(1, 7)
        a, b = xi[..., None] * angle, eta[..., None] * angle
        xi_s = xi - np.sum(self._beta * np.sin(a) * np.cosh(b), axis=-1)
        eta_s = eta - np.sum(self._beta * np.cos(a) * np.sinh(b), axis=-1)
        tau_conformal = np.sin(xi_s) / np.hypot(np.sinh(eta_s), np.cos(xi_s))
        longitude = np.degrees(np.arctan2(np.sinh(eta_s), np.cos(xi_s)))
        latitude = np.degrees(np.arctan(self._geodetic_tangent(tau_conformal)))
        longitude = wrap_longitude_deg(longitude + self.central_meridian_deg)
        return latitude[()], longitude[()]

    def grid_convergence_deg(self, latitude_deg: ArrayLike, longitude_deg: ArrayLike) -> FloatArray:
        """Bearing of grid north (+northing), degrees clockwise from true north.

        ``gamma = atan(tan(beta') tan(lambda)) + atan(q'/p')`` with ``beta'`` the conformal
        latitude, ``lambda`` the longitude from the central meridian and ``p', q'`` the
        derivatives of the series (Karney 2011, equations 23-25). East of the central
        meridian in the northern hemisphere it is positive. Arguments and errors as
        :meth:`forward`.
        """
        _, tau_c, lam, xi_s, eta_s = self._sphere(latitude_deg, longitude_deg)
        p, q = self._derivative(xi_s, eta_s)
        sphere = np.arctan2(tau_c * np.sin(lam), np.hypot(1.0, tau_c) * np.cos(lam))
        return np.asarray(np.degrees(sphere + np.arctan2(q, p)))[()]

    def point_scale(self, latitude_deg: ArrayLike, longitude_deg: ArrayLike) -> FloatArray:
        """Ratio of a short distance on the grid to the same distance on the ellipsoid.

        ``k = k0 sqrt(1 - e^2 sin^2 phi) sqrt(1 + tau^2) / sqrt(tau'^2 + cos^2 lambda)
        (A / a) sqrt(p'^2 + q'^2)``, ``tau = tan phi`` and ``tau'`` the conformal tangent
        (Karney 2011, equations 23 and 26). The same in every direction, because the
        projection is conformal. Arguments and errors as :meth:`forward`.
        """
        tau, tau_c, lam, xi_s, eta_s = self._sphere(latitude_deg, longitude_deg)
        p, q = self._derivative(xi_s, eta_s)
        sin_phi = tau / np.hypot(1.0, tau)
        sphere = (
            np.sqrt(1.0 - (self.ellipsoid.eccentricity * sin_phi) ** 2)
            * np.hypot(1.0, tau)
            / np.hypot(tau_c, np.cos(lam))
        )
        series = self._radius_m / self.ellipsoid.semi_major_axis_m * np.hypot(p, q)
        return np.asarray(self.scale_factor * sphere * series)[()]

    def _sphere(
        self, latitude_deg: ArrayLike, longitude_deg: ArrayLike
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
        """``(tau, tau', lambda, xi', eta')`` of checked points (equations 7-10)."""
        latitude, longitude = broadcast(
            "latitude_deg",
            finite("latitude_deg", latitude_deg, -90.0, 90.0),
            "longitude_deg",
            finite("longitude_deg", longitude_deg, -180.0, 360.0),
        )
        lam = np.radians(wrap_longitude_deg(longitude - self.central_meridian_deg))
        tau = np.tan(np.radians(latitude))
        tau_c = self._conformal_tangent(tau)
        xi_s = np.arctan2(tau_c, np.cos(lam))
        eta_s = np.arcsinh(np.sin(lam) / np.hypot(tau_c, np.cos(lam)))
        if np.any(np.abs(eta_s) * self._radius_m > MAX_EASTING_OFFSET_M):
            raise OutsideProjectionError(
                "longitude_deg",
                f"puts a point more than {MAX_EASTING_OFFSET_M:g} m from the central "
                f"meridian at {self.central_meridian_deg:g} degrees",
            )
        return tau, tau_c, lam, xi_s, eta_s

    def _derivative(self, xi_s: FloatArray, eta_s: FloatArray) -> tuple[FloatArray, FloatArray]:
        """``(p', q')`` of equation 24."""
        angle = 2.0 * np.arange(1, 7)
        a, b = xi_s[..., None] * angle, eta_s[..., None] * angle
        weight = angle * self._alpha
        p = 1.0 + np.sum(weight * np.cos(a) * np.cosh(b), axis=-1)
        q = np.sum(weight * np.sin(a) * np.sinh(b), axis=-1)
        return p, q

    def _conformal_tangent(self, tau: FloatArray) -> FloatArray:
        """``tau' = tau sqrt(1 + sigma^2) - sigma sqrt(1 + tau^2)`` (equations 7-9)."""
        e = self.ellipsoid.eccentricity
        sigma = np.sinh(e * np.arctanh(e * tau / np.hypot(1.0, tau)))
        out: FloatArray = tau * np.hypot(1.0, sigma) - sigma * np.hypot(1.0, tau)
        return out

    def _geodetic_tangent(self, tau_conformal: FloatArray) -> FloatArray:
        """The ``tau`` whose conformal tangent is given, by Newton's method (equations 19-21)."""
        e2 = self.ellipsoid.eccentricity**2
        tau = tau_conformal / (1.0 - e2)
        for _ in range(_NEWTON_STEPS):
            current = self._conformal_tangent(tau)
            tau = tau + (
                (tau_conformal - current)
                / np.hypot(1.0, current)
                * (1.0 + (1.0 - e2) * tau**2)
                / ((1.0 - e2) * np.hypot(1.0, tau))
            )
        return tau
