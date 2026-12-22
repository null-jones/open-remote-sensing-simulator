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

* Wood has a cellulose and hemicellulose band near 2100 nm (Schwanninger et al. 2011,
  J. Near Infrared Spectrosc. 19, 287-308).
* Styrene's aromatic C-H gives a band near 1680 nm in glass-fibre reinforced polyester
  (polystyrene: J. Pierce, StellarNet application note, Spectroscopy Online, 2012). The 2140 nm
  band position is taken from this package's own GRP spectrum, without a published source.
* Carbon-black plastics reflect little in the near infrared (Rozenstein et al. 2017, Waste
  Management 68, 38-44, abstract).
* Snow is bright in the visible, dark beyond 1500 nm, with an ice band near 1030 nm (Warren
  1982, Rev. Geophys. Space Phys. 20, 67-89).
* Wetting darkens sand (Lobell and Asner 2002, Soil Sci. Soc. Am. J. 66, 722-727). That 2200 nm
  darkens more than 1650 nm is inferred from the stronger water absorption there.

The thresholds are engineering choices of this package, not published limits, except where a
reference gives them. A range test (painted metal) is weak and says so.
The tests cannot identify a material: each
starter class's test also accepts spectra of some other classes (``starter_pack.yaml`` records
which and why). A leaf with transmittance must also conserve energy (:func:`check_leaf_pair`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from orss.errors import InvalidSelectionError

__all__ = [
    "PLAUSIBILITY_TESTS",
    "PlausibilityTest",
    "band_depth",
    "check_leaf_pair",
    "check_plausibility",
]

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

    def blue_min(self) -> float:
        """Lowest value from 400 to 450 nm (inf if the range has no sample)."""
        inside = self.v[(self.w >= 400) & (self.w <= 450)]
        return float(np.nanmin(inside)) if inside.size else float("inf")

    def minimum_nm(self, low_nm: float, high_nm: float) -> float:
        """Wavelength, nm, of the lowest value from ``low_nm`` to ``high_nm``."""
        inside = (self.w >= low_nm) & (self.w <= high_nm)
        return float(self.w[inside][np.nanargmin(self.v[inside])])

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


def _man_made(statement: str, condition: Callable[[_At], bool]) -> PlausibilityTest:
    """A test of a man-made material: the condition, and NDVI < 0.3 (not vegetation)."""
    return _test(f"{statement}; NDVI < 0.3", lambda r: r.ndvi() < 0.3 and condition(r))


def _measured(at: _At) -> Spectrum:
    return at.v[np.isfinite(at.v)]


PLAUSIBILITY_TESTS: Final = {
    "green_leaf": _test(
        "NDVI >= 0.6, NDII > 0 and R860 <= 0.55 (one leaf, not a stack)",
        lambda r: r.ndvi() >= 0.6 and r.ndii() > 0 and r(860) <= 0.55,
    ),
    "green_grass": _test(
        "NDVI >= 0.5, NDII > 0 and R860 <= 0.6",
        lambda r: r.ndvi() >= 0.5 and r.ndii() > 0 and r(860) <= 0.6,
    ),
    "dry_grass": _test("CAI > 0 and NDVI < 0.35", lambda r: r.cai() > 0 and r.ndvi() < 0.35),
    "dry_litter": _test("CAI > 0 and NDVI < 0.4", lambda r: r.cai() > 0 and r.ndvi() < 0.4),
    "bark": _test("NDVI < 0.5 and NDII < 0", lambda r: r.ndvi() < 0.5 and r.ndii() < 0),
    "dry_soil": _test(
        "NDVI < 0.4, R860 > R550, R650 > R450 and at least 0.02 from 400 to 450 nm",
        lambda r: r.ndvi() < 0.4 and r(860) > r(550) and r(650) > r(450) and r.blue_min() >= 0.02,
    ),
    "rock": _test(
        "NDVI < 0.25 and 0.03 <= R550 <= 0.8",
        lambda r: r.ndvi() < 0.25 and 0.03 <= r(550) <= 0.8,
    ),
    "limestone": _test(
        "a rock, with a carbonate band at 2340 nm (shoulders 2250 and 2395 nm) >= 0.1 deep",
        lambda r: (
            r.ndvi() < 0.25
            and 0.03 <= r(550) <= 0.8
            and band_depth(r.w, r.v, 2340, 2250, 2395) >= 0.1
        ),
    ),
    "asphalt": _man_made(
        "R550 < 0.3 and every measured value < 0.4",
        lambda r: r(550) < 0.3 and float(_measured(r).max()) < 0.4,
    ),
    "concrete": _man_made("0.1 <= R550 <= 0.6", lambda r: 0.1 <= r(550) <= 0.6),
    "paver": _man_made("R550 < 0.3", lambda r: r(550) < 0.3),
    "brick": _man_made(
        "R650 >= 0.95 R450 and R860 >= 0.95 R550",
        lambda r: r(650) >= 0.95 * r(450) and r(860) >= 0.95 * r(550),
    ),
    "concrete_block": _man_made("R550 < 0.6", lambda r: r(550) < 0.6),
    "clay_tile": _man_made("R1650 > R550 (iron-bearing fired clay)", lambda r: r(1650) > r(550)),
    "concrete_tile": _man_made("R550 < 0.3", lambda r: r(550) < 0.3),
    "dark_roofing": _man_made(
        "R550 < 0.3 and every measured value < 0.4",
        lambda r: r(550) < 0.3 and float(_measured(r).max()) < 0.4,
    ),
    "aluminium": _man_made(
        "the lowest value from 700 to 1000 nm lies between 780 and 880 nm (interband absorption)",
        lambda r: 780 <= r.minimum_nm(700, 1000) <= 880,
    ),
    "painted": _man_made(
        "every measured value in [0.02, 0.9] (a range check: paint has no common feature)",
        lambda r: bool(np.all((_measured(r) >= 0.02) & (_measured(r) <= 0.9))),
    ),
    "polyethylene": _man_made(
        "C-H band depth at 2310 nm (shoulders 2250 and 2380 nm) >= 0.1",
        lambda r: band_depth(r.w, r.v, 2310, 2250, 2380) >= 0.1,
    ),
    "pvc": _man_made(
        "C-H band depth at 1715 nm (shoulders 1650 and 1785 nm) >= 0.1",
        lambda r: band_depth(r.w, r.v, 1715, 1650, 1785) >= 0.1,
    ),
    "timber": _test(
        "cellulose band at 2100 nm (shoulders 2000 and 2215 nm) >= 0.05 with the lowest value "
        "from 2040 to 2180 nm at 2090 to 2110 nm, 0.35 <= R1650 <= 0.7, R860 > R550, NDVI < 0.4",
        # R1650: bright wood, not soil or a dark coating. The position refuses a shifted axis.
        lambda r: (
            r.ndvi() < 0.4
            and r(860) > r(550)
            and band_depth(r.w, r.v, 2100, 2000, 2215) >= 0.05
            and 0.35 <= r(1650) <= 0.7
            and 2090 <= r.minimum_nm(2040, 2180) <= 2110
        ),
    ),
    "grp": _man_made(
        "aromatic C-H band depths at 1680 nm (shoulders 1590 and 1785 nm) >= 0.2 and at 2140 nm "
        "(shoulders 2050 and 2210 nm) >= 0.15, the lowest value from 1620 to 1740 nm at 1670 to "
        "1690 nm, 0.6 <= R550 <= 0.95",
        # R550: a white sheet, neither grey nor above what a white polymer reaches.
        lambda r: (
            band_depth(r.w, r.v, 1680, 1590, 1785) >= 0.2
            and band_depth(r.w, r.v, 2140, 2050, 2210) >= 0.15
            and 1670 <= r.minimum_nm(1620, 1740) <= 1690
            and 0.6 <= r(550) <= 0.95
        ),
    ),
    "black_plastic": _man_made(
        "every measured value from 0.008 to 0.1 and R2200 <= R550",
        # the floor: the darkest sample reads 0.009; below it is a calibration or scale error
        lambda r: (
            float(_measured(r).min()) >= 0.008
            and float(_measured(r).max()) < 0.1
            and r(2200) <= r(550)
        ),
    ),
    "black_iron": _man_made(
        "every measured value < 0.1, R1650 >= 0.045 and R1650 > R550",
        # the floor separates it from the black plastics and refuses a halved scale
        lambda r: float(_measured(r).max()) < 0.1 and r(1650) >= 0.045 and r(1650) > r(550),
    ),
    "sand_dry": _test(
        "R860 > R550, R1650 >= R860 and R2200 >= 0.85 R1650 (a dry mineral surface), "
        "0.35 <= R1650 <= 0.7, the lowest value from 1850 to 2000 nm at 1915 to 1935 nm "
        "(water), NDVI < 0.25",
        lambda r: (
            r.ndvi() < 0.25
            and r(860) > r(550)
            and r(1650) >= r(860)
            and r(2200) >= 0.85 * r(1650)
            and 0.35 <= r(1650) <= 0.7
            and 1915 <= r.minimum_nm(1850, 2000) <= 1935
        ),
    ),
    "sand_wet": _test(
        "R860 > R550, 0.1 <= R1650 < 0.25, R2200 <= 0.85 R1650 (water in a mineral surface), "
        "the lowest value from 1850 to 2000 nm at 1915 to 1950 nm, NDVI < 0.25",
        lambda r: (
            r.ndvi() < 0.25
            and r(860) > r(550)
            and 0.1 <= r(1650) < 0.25
            and r(2200) <= 0.85 * r(1650)
            and 1915 <= r.minimum_nm(1850, 2000) <= 1950
        ),
    ),
    "snow": _test(
        "0.5 <= R550 <= 1, R1650 < 0.15 and an ice band at 1030 nm (shoulders 930 and 1090 nm) "
        ">= 0.1 with the lowest value from 980 to 1070 nm at 1010 to 1030 nm",
        lambda r: (
            0.5 <= r(550) <= 1
            and r(1650) < 0.15
            and band_depth(r.w, r.v, 1030, 930, 1090) >= 0.1
            and 1010 <= r.minimum_nm(980, 1070) <= 1030
        ),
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


def check_leaf_pair(
    wavelength_nm: Spectrum, reflectance: Spectrum, transmittance: Spectrum
) -> bool:
    """True if one leaf's reflectance and transmittance are physically possible.

    ``R + T <= 1`` wherever both are measured (energy conservation), and ``R`` at 860 nm is at
    most 0.55 (a higher value reads like a stack of leaves).

    Args:
        wavelength_nm: strictly increasing, nm.
        reflectance, transmittance: fractions, same length; NaN where unmeasured.
    """
    w = np.asarray(wavelength_nm)
    total = np.asarray(reflectance) + np.asarray(transmittance)
    conserves = bool(np.all(total[np.isfinite(total)] <= 1.0))
    return conserves and float(np.interp(860, w, reflectance)) <= 0.55
