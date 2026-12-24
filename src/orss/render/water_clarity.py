"""How clear a water is, in the two numbers that people measure: ``Kd(490)`` and the Secchi depth
(WP-8.5a). Both come from the same solver as the water column, under the sun alone."""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from orss.render.fresnel import fresnel_reflectance
from orss.render.water_column import WaterOptics
from orss.render.water_solver import SolverSettings, underwater_fields

__all__ = ["SECCHI_LIMIT_M", "Clarity", "diffuse_attenuation", "water_clarity"]

#: coarse: irradiance and the radiance straight up do not need azimuth, and 8 directions are
#: within 1 % of 16
_SETTINGS = SolverSettings(nodes=8, modes=1, thin_tau=1e-6)
#: the wavelengths among which the clearest is looked for, nm
_WINDOW_NM = tuple(float(w) for w in range(440, 671, 10))
#: clearer than this, the Secchi depth is only said to be over it, m
SECCHI_LIMIT_M = 50.0
#: contrast that the eye still sees, sr^-1, and the reflectance of the disk as seen (Lee et
#: al., 2015); both not read in the paper: illustrative
_EYE_THRESHOLD_PER_SR = 0.013
_DISK_PER_SR = 0.14


@dataclass(frozen=True)
class Clarity:
    """The clarity of a water under one sun.

    Attributes:
        kd_490_per_m: diffuse attenuation coefficient of downwelling irradiance at 490 nm, m^-1.
        secchi_m: Secchi depth, m; :data:`SECCHI_LIMIT_M` stands for that or more.
        secchi_nm: the wavelength, nm, at which the water is clearest (that of the formula).
        kd_min_per_m: ``Kd`` there, m^-1.
        sun_zenith_deg: the sun they were computed for.
    """

    kd_490_per_m: float
    secchi_m: float
    secchi_nm: float
    kd_min_per_m: float
    sun_zenith_deg: float


def diffuse_attenuation(
    optics: WaterOptics, wavelength_nm: float, sun_zenith_deg: float
) -> tuple[float, float]:
    """``(Kd, Rrs)`` at ``wavelength_nm`` in endlessly deep water.

    ``Kd = ln(Ed(0) / Ed(z)) / z``, m^-1, with ``z`` the depth where the downwelling irradiance
    ``Ed`` has fallen to ``1/e`` of its value just below the surface (found by iteration).
    ``Rrs = (1 - F) / n^2 Lu(0) / cos(sun)``, sr^-1: the water-leaving radiance straight up over
    the irradiance on the surface, the sun alone. The water must scatter.
    """

    def fields(depth_m: float, bottom_m: float) -> tuple[float, float]:
        ed, _, lu = underwater_fields(
            optics, [wavelength_nm], sun_zenith_deg, depth_m, bottom_m, 0.0, _SETTINGS
        )
        return float(ed[0]), float(lu[0])

    a, n, k = optics.evaluate(wavelength_nm)
    total = float(a) + float(optics.scattering(wavelength_nm).sum())
    # the first guess of the depth of 1/e: a few times too shallow in cloudy water
    depth = 1.0 / max(float(a) + 0.02 * (total - float(a)), 1e-4)
    far = 20.0 * depth
    surface, lu = fields(0.0, far)
    for _ in range(4):
        below, _ = fields(depth, far)
        kd = math.log(surface / below) / depth
        depth = 1.0 / kd
    above = (1.0 - float(fresnel_reflectance(1.0, n, k))) / float(n) ** 2
    return kd, above * lu / math.cos(math.radians(sun_zenith_deg))


_CACHED: OrderedDict[tuple[str, float], Clarity] = OrderedDict()
_CACHE_SIZE = 32
_LOCK = threading.Lock()


def water_clarity(optics: WaterOptics, sun_zenith_deg: float) -> Clarity:
    """``Kd(490)`` and the Secchi depth of ``optics``, endlessly deep, for a sun at
    ``sun_zenith_deg`` (degrees from the zenith, in [0, 90)).

    ``Kd`` as :func:`diffuse_attenuation`. The Secchi depth is that of Lee et al., Remote Sens.
    Environ. 169, 139 (2015)::

        Z = ln(|0.14 - Rrs| / 0.013) / (2.5 min Kd)

    with ``min Kd`` over 440 to 670 nm every 10 nm (below 440 nm the
    water's absorption rests on too little), at most 50 m and ``Rrs`` at that wavelength. The paper
    was not read: the constants 0.14 and 0.013 sr^-1 are illustrative. It assumes water of one
    content at all depths.
    """
    key = (optics.digest(), float(sun_zenith_deg))
    with _LOCK:
        found = _CACHED.get(key)
        if found is None:
            found = _CACHED[key] = _clarity(optics, float(sun_zenith_deg))
            while len(_CACHED) > _CACHE_SIZE:
                _CACHED.popitem(last=False)
    return found


def _clarity(optics: WaterOptics, sun_zenith_deg: float) -> Clarity:
    each = [diffuse_attenuation(optics, w, sun_zenith_deg) for w in _WINDOW_NM]
    best = int(np.argmin([kd for kd, _ in each]))
    kd, rrs = each[best]
    secchi = math.log(abs(_DISK_PER_SR - rrs) / _EYE_THRESHOLD_PER_SR) / (2.5 * kd)
    return Clarity(
        kd_490_per_m=each[_WINDOW_NM.index(490.0)][0],
        secchi_m=min(max(secchi, 0.0), SECCHI_LIMIT_M),
        secchi_nm=_WINDOW_NM[best],
        kd_min_per_m=kd,
        sun_zenith_deg=sun_zenith_deg,
    )
