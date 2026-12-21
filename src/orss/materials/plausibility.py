"""Physical plausibility tests for the spectra of a material class.

Each test is a named, stated condition on a reflectance spectrum (fraction, 0 to 1) on a
wavelength grid in nm. They catch a spectrum of the wrong thing or in the wrong state (a bare
soil called a leaf, a dry grass called green); they do not prove a spectrum right. Indices:

* NDVI = (R860 - R670) / (R860 + R670) (Rouse et al. 1974, NASA SP-351, 309-317).
* NDII = (R860 - R1650) / (R860 + R1650) (Hardisky et al. 1983, Photogramm. Eng. Remote
  Sensing 49, 77-83): positive for a leaf that holds water.
* CAI = 0.5 (R2000 + R2200) - R2100, cellulose absorption index (Nagler et al. 2000, Remote
  Sensing of Environment 71, 207-215): positive for dry plant matter.
* Band depth = 1 - R(centre) / continuum, the continuum being the straight line between the
  two shoulders (Clark and Roush 1984, J. Geophys. Res. 89, 6329-6340). Polyethylene has a
  C-H feature near 2310 nm and PVC one near 1715 nm.

The thresholds are engineering choices of this package, not published limits, except where a
reference gives them. A range test (painted metal) is weak and says so.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from orss.errors import InvalidSelectionError

__all__ = ["PLAUSIBILITY_TESTS", "PlausibilityTest", "band_depth", "check_plausibility"]

Spectrum = NDArray[np.floating]


@dataclass(frozen=True, slots=True)
class PlausibilityTest:
    """A named condition: ``statement`` says it in words; ``passes(wavelength_nm, values)``."""

    statement: str
    passes: Callable[[Spectrum, Spectrum], bool]


class _At:
    def __init__(self, wavelength_nm: Spectrum, values: Spectrum) -> None:
        self.w, self.v = wavelength_nm, values

    def __call__(self, nm: float) -> float:
        """Reflectance (fraction) at ``nm``, linear between grid points."""
        return float(np.interp(nm, self.w, self.v))

    def ndvi(self) -> float:
        nir, red = self(860), self(670)
        return (nir - red) / (nir + red)

    def ndii(self) -> float:
        nir, swir = self(860), self(1650)
        return (nir - swir) / (nir + swir)

    def cai(self) -> float:
        return 0.5 * (self(2000) + self(2200)) - self(2100)


def band_depth(
    wavelength_nm: Spectrum, values: Spectrum, centre_nm: float, low_nm: float, high_nm: float
) -> float:
    """Depth of an absorption feature (fraction, 0 is none; negative is a peak).

    ``1 - R(centre) / C``, with ``C`` the straight line from ``R(low_nm)`` to ``R(high_nm)``
    evaluated at ``centre_nm`` (Clark and Roush 1984). Wavelengths in nm, ``low < centre <
    high``; returns 0 where the continuum is not positive.
    """
    at = _At(wavelength_nm, values)
    fraction = (centre_nm - low_nm) / (high_nm - low_nm)
    continuum = at(low_nm) + (at(high_nm) - at(low_nm)) * fraction
    return 1.0 - at(centre_nm) / continuum if continuum > 0 else 0.0


def _test(statement: str, condition: Callable[[_At], bool]) -> PlausibilityTest:
    return PlausibilityTest(statement, lambda w, v: condition(_At(w, v)))


def _measured(at: _At) -> Spectrum:
    return at.v[np.isfinite(at.v)]


PLAUSIBILITY_TESTS: Final = {
    "green_leaf": _test("NDVI >= 0.6 and NDII > 0", lambda r: r.ndvi() >= 0.6 and r.ndii() > 0),
    "dry_litter": _test("CAI > 0 and NDVI < 0.4", lambda r: r.cai() > 0 and r.ndvi() < 0.4),
    "bark": _test("NDVI < 0.5 and NDII < 0", lambda r: r.ndvi() < 0.5 and r.ndii() < 0),
    "dry_soil": _test(
        "NDVI < 0.4, R860 > R550 and R650 > R450 (reddening, no vegetation)",
        lambda r: r.ndvi() < 0.4 and r(860) > r(550) and r(650) > r(450),
    ),
    "rock": _test(
        "NDVI < 0.25 and 0.03 <= R550 <= 0.8",
        lambda r: r.ndvi() < 0.25 and 0.03 <= r(550) <= 0.8,
    ),
    "asphalt": _test(
        "R550 < 0.3, every measured value < 0.4 and NDVI < 0.2",
        lambda r: r(550) < 0.3 and float(_measured(r).max()) < 0.4 and r.ndvi() < 0.2,
    ),
    "concrete": _test(
        "0.1 <= R550 <= 0.6 and NDVI < 0.2", lambda r: 0.1 <= r(550) <= 0.6 and r.ndvi() < 0.2
    ),
    "paver": _test("R550 < 0.3 and NDVI < 0.2", lambda r: r(550) < 0.3 and r.ndvi() < 0.2),
    "brick": _test(
        "R650 >= 0.95 R450 and R860 >= 0.95 R550 (no blue or visible peak)",
        lambda r: r(650) >= 0.95 * r(450) and r(860) >= 0.95 * r(550),
    ),
    "concrete_block": _test("R550 < 0.6 and NDVI < 0.4", lambda r: r(550) < 0.6 and r.ndvi() < 0.4),
    "clay_tile": _test("R1650 > R550 (iron-bearing fired clay)", lambda r: r(1650) > r(550)),
    "concrete_tile": _test("R550 < 0.3", lambda r: r(550) < 0.3),
    "dark_roofing": _test(
        "R550 < 0.3 and every measured value < 0.4",
        lambda r: r(550) < 0.3 and float(_measured(r).max()) < 0.4,
    ),
    "bare_metal": _test(
        "every measured value in [0.1, 0.9] and NDVI < 0.2",
        lambda r: bool(np.all((_measured(r) >= 0.1) & (_measured(r) <= 0.9))) and r.ndvi() < 0.2,
    ),
    "painted": _test(
        "every measured value in [0.02, 0.9] (a range check only: paint has no common feature)",
        lambda r: bool(np.all((_measured(r) >= 0.02) & (_measured(r) <= 0.9))),
    ),
    "polyethylene": _test(
        "C-H band depth at 2310 nm (shoulders 2250 and 2380 nm) >= 0.1",
        lambda r: band_depth(r.w, r.v, 2310, 2250, 2380) >= 0.1,
    ),
    "pvc": _test(
        "C-H band depth at 1715 nm (shoulders 1650 and 1785 nm) >= 0.1",
        lambda r: band_depth(r.w, r.v, 1715, 1650, 1785) >= 0.1,
    ),
    "flat_grey": _test(
        "every value equal to the first (synthetic flat panel)",
        lambda r: bool(np.allclose(r.v, r.v[0], rtol=0, atol=1e-6)),
    ),
}


def check_plausibility(name: str, wavelength_nm: Spectrum, values: Spectrum) -> bool:
    """True if the spectrum passes the named test (see :data:`PLAUSIBILITY_TESTS`).

    Args:
        name: a key of :data:`PLAUSIBILITY_TESTS`.
        wavelength_nm: strictly increasing, nm.
        values: reflectance, fraction, same length; NaN (unmeasured) is allowed only away from
            the wavelengths the test reads.

    Raises:
        InvalidSelectionError: ``name`` is not a known test.
    """
    test = PLAUSIBILITY_TESTS.get(name)
    if test is None:
        raise InvalidSelectionError(
            f"plausibility test must be one of {sorted(PLAUSIBILITY_TESTS)}, got {name!r}"
        )
    return test.passes(np.asarray(wavelength_nm), np.asarray(values))
