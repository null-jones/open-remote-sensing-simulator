"""Solar position, Earth-Sun distance and direction vectors.

Algorithm
---------
The Sun's position is computed with the NREL Solar Position Algorithm (SPA) of Reda and Andreas
(2004), implemented here from the published equations and tables, not from any library:

    I. Reda and A. Andreas, "Solar position algorithm for solar radiation applications",
    Solar Energy 76(5), 577-589, 2004, doi:10.1016/j.solener.2003.12.003; NREL technical
    report NREL/TP-560-34302 (revised January 2008, includes the 2007 corrigendum),
    https://www.osti.gov/biblio/15003974.

The equation numbers in the comments below are those of the report. The tables of periodic terms
(report Table A4.2: Earth heliocentric longitude, latitude and radius vector; Table A4.3:
nutation) were transcribed from the report: Table A4.2 mechanically from the text of the PDF,
Table A4.3 by hand from the page images. Claimed accuracy: +-0.0003 degrees in zenith and
azimuth for the years -2000 to 6000. Python's ``datetime`` supports years 1 to 9999, so the
validity window enforced here is the years 1 to 6000.

Conventions
-----------
* Local frame: east-north-up (ENU), z up.
* Azimuth: degrees clockwise from north (0 north, 90 east, 180 south, 270 west), in [0, 360).
  The solar azimuth is the direction *towards* the Sun.
* Zenith: degrees from the local vertical. It is *geometric*: the report's atmospheric
  refraction correction (its Eq. 42) is not applied. A Sun below the horizon is a valid result
  (zenith above 90).
* Longitude is positive east. Latitude is geodetic and positive north. Height is metres above
  the reference ellipsoid and is used only in the topocentric parallax correction (Eqs. 34-36).
  It is the height of an *observer* (a site, a tower, an aircraft) and is limited to
  ``MIN_HEIGHT_M`` = -500 m (just below the Dead Sea shore, the lowest exposed land, -430 m) to
  ``MAX_HEIGHT_M`` = 100 000 m (beyond any aircraft or balloon sensor; the record balloon flight
  is about 53 km). The Sun's direction seen from a satellite is not an observer height for this
  algorithm (the parallax of a point at orbital height is not what Eqs. 34-36 model), so
  satellites are outside the range: use the position of the sub-satellite point instead.
* Time is UTC, supplied as a timezone-aware ``datetime`` with a zero UTC offset, and is treated
  as UT1 (the report's UT): the difference UT1 - UTC is below 0.9 s by construction, which moves
  the Sun by under 0.004 degrees. Calendar dates are read as proleptic Gregorian (as Python's
  ``datetime`` is); the report's Julian-calendar branch for dates before 1582-10-15 is not used.

Delta T
-------
SPA needs delta T = TT - UT1 only to evaluate the slowly varying ephemeris terms at Terrestrial
Time (Eqs. 5-7). The default is the constant ``DEFAULT_DELTA_T_S`` = 69.0 s, representative of the
2020s (USNO/IERS values are about 69.4 s in 2020 and 69.2 s in 2024). An error of delta T of one
minute changes the ephemeris epoch by 60 s and the Sun's ecliptic longitude by about
7e-4 degrees, so a constant is adequate at the 0.01 degree level for 2000-2050 (delta T is 64 s
in 2000 and expected to be about 70-75 s in 2050). Pass ``delta_t_s`` to override it.
The accepted range depends on the year ``y``::

    |delta_t_s| <= min(MAX_ABS_DELTA_T_S, 7200 + 64 u^2) s,    u = (y - 1820) / 100

``64 u^2`` is twice the leading term of the long-term parabola ``delta T = -20 + 32 u^2`` s used
by the NASA eclipse site's polynomial expressions (Espenak and Meeus, after Morrison and
Stephenson 2004, https://eclipse.gsfc.nasa.gov/SEhelp/deltatpoly2004.html). The envelope is
deliberately generous (two hours of slack): it is a guard against unit mistakes, not an estimate of
delta T. It is about 7500 s for the 2020s, so 69000 (69 s written in milliseconds) is refused,
about 28000 s at year 1 (the page's value there is about 1.06e4 s) and capped at 86400 s from
about year 5300. A value in milliseconds is accepted again only where the envelope passes it
(years after about 4900). For several times, the year closest to 1820 sets the
limit.
"""

from __future__ import annotations

import numbers
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orss.errors import (
    InputShapeError,
    InvalidDeltaTError,
    InvalidHeightError,
    InvalidLatitudeError,
    InvalidLongitudeError,
    InvalidTimeError,
    InvalidVectorError,
    NaiveDatetimeError,
    NonFiniteInputError,
    NonUtcTimezoneError,
    YearOutOfRangeError,
)

__all__ = [
    "DEFAULT_DELTA_T_S",
    "MAX_ABS_DELTA_T_S",
    "MAX_HEIGHT_M",
    "MIN_HEIGHT_M",
    "SolarPosition",
    "angles_from_vector",
    "direction_vector",
    "solar_position",
]

#: Default delta T = TT - UT1 in seconds (see the module docstring).
DEFAULT_DELTA_T_S = 69.0

#: Accepted observer heights above the ellipsoid, metres (see the module docstring).
MIN_HEIGHT_M = -500.0
MAX_HEIGHT_M = 100_000.0

#: Largest accepted ``abs(delta_t_s)`` in any year, seconds; the limit for a given year is
#: smaller (see the module docstring).
MAX_ABS_DELTA_T_S = 86_400.0
# The year-dependent limit: _DELTA_T_SLACK_S + _DELTA_T_PARABOLA_S * ((year - 1820) / 100)**2.
_DELTA_T_SLACK_S = 7200.0
_DELTA_T_PARABOLA_S = 64.0

#: Validity of the algorithm intersected with the years Python's ``datetime`` can represent.
_MIN_YEAR = 1
_MAX_YEAR = 6000

FloatArray = NDArray[np.float64]
_Terms = tuple[tuple[float, float, float], ...]


# Report Table A4.2: Earth periodic terms. Each row is (A, B, C) for the term A cos(B + C JME);
# A is in units of 1e-8 radian (L, B) or 1e-8 AU (R), B in radians, C in radians per millennium.
_L0: _Terms = (
    (175347046, 0, 0),
    (3341656, 4.6692568, 6283.07585),
    (34894, 4.6261, 12566.1517),
    (3497, 2.7441, 5753.3849),
    (3418, 2.8289, 3.5231),
    (3136, 3.6277, 77713.7715),
    (2676, 4.4181, 7860.4194),
    (2343, 6.1352, 3930.2097),
    (1324, 0.7425, 11506.7698),
    (1273, 2.0371, 529.691),
    (1199, 1.1096, 1577.3435),
    (990, 5.233, 5884.927),
    (902, 2.045, 26.298),
    (857, 3.508, 398.149),
    (780, 1.179, 5223.694),
    (753, 2.533, 5507.553),
    (505, 4.583, 18849.228),
    (492, 4.205, 775.523),
    (357, 2.92, 0.067),
    (317, 5.849, 11790.629),
    (284, 1.899, 796.298),
    (271, 0.315, 10977.079),
    (243, 0.345, 5486.778),
    (206, 4.806, 2544.314),
    (205, 1.869, 5573.143),
    (202, 2.458, 6069.777),
    (156, 0.833, 213.299),
    (132, 3.411, 2942.463),
    (126, 1.083, 20.775),
    (115, 0.645, 0.98),
    (103, 0.636, 4694.003),
    (102, 0.976, 15720.839),
    (102, 4.267, 7.114),
    (99, 6.21, 2146.17),
    (98, 0.68, 155.42),
    (86, 5.98, 161000.69),
    (85, 1.3, 6275.96),
    (85, 3.67, 71430.7),
    (80, 1.81, 17260.15),
    (79, 3.04, 12036.46),
    (75, 1.76, 5088.63),
    (74, 3.5, 3154.69),
    (74, 4.68, 801.82),
    (70, 0.83, 9437.76),
    (62, 3.98, 8827.39),
    (61, 1.82, 7084.9),
    (57, 2.78, 6286.6),
    (56, 4.39, 14143.5),
    (56, 3.47, 6279.55),
    (52, 0.19, 12139.55),
    (52, 1.33, 1748.02),
    (51, 0.28, 5856.48),
    (49, 0.49, 1194.45),
    (41, 5.37, 8429.24),
    (41, 2.4, 19651.05),
    (39, 6.17, 10447.39),
    (37, 6.04, 10213.29),
    (37, 2.57, 1059.38),
    (36, 1.71, 2352.87),
    (36, 1.78, 6812.77),
    (33, 0.59, 17789.85),
    (30, 0.44, 83996.85),
    (30, 2.74, 1349.87),
    (25, 3.16, 4690.48),
)
_L1: _Terms = (
    (628331966747, 0, 0),
    (206059, 2.678235, 6283.07585),
    (4303, 2.6351, 12566.1517),
    (425, 1.59, 3.523),
    (119, 5.796, 26.298),
    (109, 2.966, 1577.344),
    (93, 2.59, 18849.23),
    (72, 1.14, 529.69),
    (68, 1.87, 398.15),
    (67, 4.41, 5507.55),
    (59, 2.89, 5223.69),
    (56, 2.17, 155.42),
    (45, 0.4, 796.3),
    (36, 0.47, 775.52),
    (29, 2.65, 7.11),
    (21, 5.34, 0.98),
    (19, 1.85, 5486.78),
    (19, 4.97, 213.3),
    (17, 2.99, 6275.96),
    (16, 0.03, 2544.31),
    (16, 1.43, 2146.17),
    (15, 1.21, 10977.08),
    (12, 2.83, 1748.02),
    (12, 3.26, 5088.63),
    (12, 5.27, 1194.45),
    (12, 2.08, 4694),
    (11, 0.77, 553.57),
    (10, 1.3, 6286.6),
    (10, 4.24, 1349.87),
    (9, 2.7, 242.73),
    (9, 5.64, 951.72),
    (8, 5.3, 2352.87),
    (6, 2.65, 9437.76),
    (6, 4.67, 4690.48),
)
_L2: _Terms = (
    (52919, 0, 0),
    (8720, 1.0721, 6283.0758),
    (309, 0.867, 12566.152),
    (27, 0.05, 3.52),
    (16, 5.19, 26.3),
    (16, 3.68, 155.42),
    (10, 0.76, 18849.23),
    (9, 2.06, 77713.77),
    (7, 0.83, 775.52),
    (5, 4.66, 1577.34),
    (4, 1.03, 7.11),
    (4, 3.44, 5573.14),
    (3, 5.14, 796.3),
    (3, 6.05, 5507.55),
    (3, 1.19, 242.73),
    (3, 6.12, 529.69),
    (3, 0.31, 398.15),
    (3, 2.28, 553.57),
    (2, 4.38, 5223.69),
    (2, 3.75, 0.98),
)
_L3: _Terms = (
    (289, 5.844, 6283.076),
    (35, 0, 0),
    (17, 5.49, 12566.15),
    (3, 5.2, 155.42),
    (1, 4.72, 3.52),
    (1, 5.3, 18849.23),
    (1, 5.97, 242.73),
)
_L4: _Terms = (
    (114, 3.142, 0),
    (8, 4.13, 6283.08),
    (1, 3.84, 12566.15),
)
_L5: _Terms = ((1, 3.14, 0),)
_B0: _Terms = (
    (280, 3.199, 84334.662),
    (102, 5.422, 5507.553),
    (80, 3.88, 5223.69),
    (44, 3.7, 2352.87),
    (32, 4, 1577.34),
)
_B1: _Terms = (
    (9, 3.9, 5507.55),
    (6, 1.73, 5223.69),
)
_R0: _Terms = (
    (100013989, 0, 0),
    (1670700, 3.0984635, 6283.07585),
    (13956, 3.05525, 12566.1517),
    (3084, 5.1985, 77713.7715),
    (1628, 1.1739, 5753.3849),
    (1576, 2.8469, 7860.4194),
    (925, 5.453, 11506.77),
    (542, 4.564, 3930.21),
    (472, 3.661, 5884.927),
    (346, 0.964, 5507.553),
    (329, 5.9, 5223.694),
    (307, 0.299, 5573.143),
    (243, 4.273, 11790.629),
    (212, 5.847, 1577.344),
    (186, 5.022, 10977.079),
    (175, 3.012, 18849.228),
    (110, 5.055, 5486.778),
    (98, 0.89, 6069.78),
    (86, 5.69, 15720.84),
    (86, 1.27, 161000.69),
    (65, 0.27, 17260.15),
    (63, 0.92, 529.69),
    (57, 2.01, 83996.85),
    (56, 5.24, 71430.7),
    (49, 3.25, 2544.31),
    (47, 2.58, 775.52),
    (45, 5.54, 9437.76),
    (43, 6.01, 6275.96),
    (39, 5.36, 4694),
    (38, 2.39, 8827.39),
    (37, 0.83, 19651.05),
    (37, 4.9, 12139.55),
    (36, 1.67, 12036.46),
    (35, 1.84, 2942.46),
    (33, 0.24, 7084.9),
    (32, 0.18, 5088.63),
    (32, 1.78, 398.15),
    (28, 1.21, 6286.6),
    (28, 1.9, 6279.55),
    (26, 4.59, 10447.39),
)
_R1: _Terms = (
    (103019, 1.10749, 6283.07585),
    (1721, 1.0644, 12566.1517),
    (702, 3.142, 0),
    (32, 1.02, 18849.23),
    (31, 2.84, 5507.55),
    (25, 1.32, 5223.69),
    (18, 1.42, 1577.34),
    (10, 5.91, 10977.08),
    (9, 1.42, 6275.96),
    (9, 0.27, 5486.78),
)
_R2: _Terms = (
    (4359, 5.7846, 6283.0758),
    (124, 5.579, 12566.152),
    (12, 3.14, 0),
    (9, 3.63, 77713.77),
    (6, 1.87, 5573.14),
    (3, 5.47, 18849.23),
)
_R3: _Terms = (
    (145, 4.273, 6283.076),
    (7, 3.92, 12566.15),
)
_R4: _Terms = ((4, 2.56, 6283.08),)

# Report Table A4.3: periodic terms for the nutation in longitude and obliquity. Each row is
# (Y0, Y1, Y2, Y3, Y4, a, b, c, d): integer multipliers of X0..X4 and the coefficients
# (a + b*JCE) of the sine term in delta-psi and (c + d*JCE) of the cosine term in delta-epsilon,
# both in units of 0.0001 arc second.
_NUTATION: tuple[tuple[int, int, int, int, int, float, float, float, float], ...] = (
    (0, 0, 0, 0, 1, -171996.0, -174.2, 92025.0, 8.9),
    (-2, 0, 0, 2, 2, -13187.0, -1.6, 5736.0, -3.1),
    (0, 0, 0, 2, 2, -2274.0, -0.2, 977.0, -0.5),
    (0, 0, 0, 0, 2, 2062.0, 0.2, -895.0, 0.5),
    (0, 1, 0, 0, 0, 1426.0, -3.4, 54.0, -0.1),
    (0, 0, 1, 0, 0, 712.0, 0.1, -7.0, 0.0),
    (-2, 1, 0, 2, 2, -517.0, 1.2, 224.0, -0.6),
    (0, 0, 0, 2, 1, -386.0, -0.4, 200.0, 0.0),
    (0, 0, 1, 2, 2, -301.0, 0.0, 129.0, -0.1),
    (-2, -1, 0, 2, 2, 217.0, -0.5, -95.0, 0.3),
    (-2, 0, 1, 0, 0, -158.0, 0.0, 0.0, 0.0),
    (-2, 0, 0, 2, 1, 129.0, 0.1, -70.0, 0.0),
    (0, 0, -1, 2, 2, 123.0, 0.0, -53.0, 0.0),
    (2, 0, 0, 0, 0, 63.0, 0.0, 0.0, 0.0),
    (0, 0, 1, 0, 1, 63.0, 0.1, -33.0, 0.0),
    (2, 0, -1, 2, 2, -59.0, 0.0, 26.0, 0.0),
    (0, 0, -1, 0, 1, -58.0, -0.1, 32.0, 0.0),
    (0, 0, 1, 2, 1, -51.0, 0.0, 27.0, 0.0),
    (-2, 0, 2, 0, 0, 48.0, 0.0, 0.0, 0.0),
    (0, 0, -2, 2, 1, 46.0, 0.0, -24.0, 0.0),
    (2, 0, 0, 2, 2, -38.0, 0.0, 16.0, 0.0),
    (0, 0, 2, 2, 2, -31.0, 0.0, 13.0, 0.0),
    (0, 0, 2, 0, 0, 29.0, 0.0, 0.0, 0.0),
    (-2, 0, 1, 2, 2, 29.0, 0.0, -12.0, 0.0),
    (0, 0, 0, 2, 0, 26.0, 0.0, 0.0, 0.0),
    (-2, 0, 0, 2, 0, -22.0, 0.0, 0.0, 0.0),
    (0, 0, -1, 2, 1, 21.0, 0.0, -10.0, 0.0),
    (0, 2, 0, 0, 0, 17.0, -0.1, 0.0, 0.0),
    (2, 0, -1, 0, 1, 16.0, 0.0, -8.0, 0.0),
    (-2, 2, 0, 2, 2, -16.0, 0.1, 7.0, 0.0),
    (0, 1, 0, 0, 1, -15.0, 0.0, 9.0, 0.0),
    (-2, 0, 1, 0, 1, -13.0, 0.0, 7.0, 0.0),
    (0, -1, 0, 0, 1, -12.0, 0.0, 6.0, 0.0),
    (0, 0, 2, -2, 0, 11.0, 0.0, 0.0, 0.0),
    (2, 0, -1, 2, 1, -10.0, 0.0, 5.0, 0.0),
    (2, 0, 1, 2, 2, -8.0, 0.0, 3.0, 0.0),
    (0, 1, 0, 2, 2, 7.0, 0.0, -3.0, 0.0),
    (-2, 1, 1, 0, 0, -7.0, 0.0, 0.0, 0.0),
    (0, -1, 0, 2, 2, -7.0, 0.0, 3.0, 0.0),
    (2, 0, 0, 2, 1, -7.0, 0.0, 3.0, 0.0),
    (2, 0, 1, 0, 0, 6.0, 0.0, 0.0, 0.0),
    (-2, 0, 2, 2, 2, 6.0, 0.0, -3.0, 0.0),
    (-2, 0, 1, 2, 1, 6.0, 0.0, -3.0, 0.0),
    (2, 0, -2, 0, 1, -6.0, 0.0, 3.0, 0.0),
    (2, 0, 0, 0, 1, -6.0, 0.0, 3.0, 0.0),
    (0, -1, 1, 0, 0, 5.0, 0.0, 0.0, 0.0),
    (-2, -1, 0, 2, 1, -5.0, 0.0, 3.0, 0.0),
    (-2, 0, 0, 0, 1, -5.0, 0.0, 3.0, 0.0),
    (0, 0, 2, 2, 1, -5.0, 0.0, 3.0, 0.0),
    (-2, 0, 2, 0, 1, 4.0, 0.0, 0.0, 0.0),
    (-2, 1, 0, 2, 1, 4.0, 0.0, 0.0, 0.0),
    (0, 0, 1, -2, 0, 4.0, 0.0, 0.0, 0.0),
    (-1, 0, 1, 0, 0, -4.0, 0.0, 0.0, 0.0),
    (-2, 1, 0, 0, 0, -4.0, 0.0, 0.0, 0.0),
    (1, 0, 0, 0, 0, -4.0, 0.0, 0.0, 0.0),
    (0, 0, 1, 2, 0, 3.0, 0.0, 0.0, 0.0),
    (0, 0, -2, 2, 2, -3.0, 0.0, 0.0, 0.0),
    (-1, -1, 1, 0, 0, -3.0, 0.0, 0.0, 0.0),
    (0, 1, 1, 0, 0, -3.0, 0.0, 0.0, 0.0),
    (0, -1, 1, 2, 2, -3.0, 0.0, 0.0, 0.0),
    (2, -1, -1, 2, 2, -3.0, 0.0, 0.0, 0.0),
    (0, 0, 3, 2, 2, -3.0, 0.0, 0.0, 0.0),
    (2, -1, 0, 2, 2, -3.0, 0.0, 0.0, 0.0),
)


def _series(terms: _Terms, jme: FloatArray) -> FloatArray:
    """Sum of one periodic-term group, ``sum_i A_i cos(B_i + C_i JME)`` (Eqs. 9-10), in radians."""
    table = np.asarray(terms, dtype=np.float64)
    amp, phase, freq = table[:, 0], table[:, 1], table[:, 2]
    result: FloatArray = np.sum(amp * np.cos(phase + freq * jme[..., np.newaxis]), axis=-1)
    return result


def _expand(groups: Sequence[_Terms], jme: FloatArray) -> FloatArray:
    """Combine term groups as ``(X0 + X1 JME + X2 JME^2 + ...) / 1e8`` (Eq. 11)."""
    total = np.zeros_like(jme)
    for power, terms in enumerate(groups):
        total = total + _series(terms, jme) * jme**power
    result: FloatArray = total / 1.0e8
    return result


def _nutation_deg(jce: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Nutation in longitude and obliquity in degrees (Eqs. 15-23)."""
    x0 = 297.85036 + 445267.111480 * jce - 0.0019142 * jce**2 + jce**3 / 189474.0
    x1 = 357.52772 + 35999.050340 * jce - 0.0001603 * jce**2 - jce**3 / 300000.0
    x2 = 134.96298 + 477198.867398 * jce + 0.0086972 * jce**2 + jce**3 / 56250.0
    x3 = 93.27191 + 483202.017538 * jce - 0.0036825 * jce**2 + jce**3 / 327270.0
    x4 = 125.04452 - 1934.136261 * jce + 0.0020708 * jce**2 + jce**3 / 450000.0
    table = np.asarray(_NUTATION, dtype=np.float64)
    multipliers, a, b, c, d = table[:, :5], table[:, 5], table[:, 6], table[:, 7], table[:, 8]
    x = np.stack([x0, x1, x2, x3, x4], axis=-1)
    arg_rad = np.radians(x @ multipliers.T)
    jce_col = jce[..., np.newaxis]
    d_psi = np.sum((a + b * jce_col) * np.sin(arg_rad), axis=-1) / 36_000_000.0
    d_eps = np.sum((c + d * jce_col) * np.cos(arg_rad), axis=-1) / 36_000_000.0
    return d_psi, d_eps


_TIME_HELP = (
    "pass timezone-aware UTC datetimes such as datetime(2026, 6, 21, 12, tzinfo=UTC), "
    "or a sequence or numpy object array of them"
)


def _contains_datetime64(time_utc: Any) -> bool:
    if isinstance(time_utc, np.datetime64):
        return True
    if isinstance(time_utc, np.ndarray):
        if time_utc.dtype.kind == "M":
            return True
        if time_utc.dtype.kind != "O":
            return False
    if isinstance(time_utc, str | bytes | datetime):
        return False
    items = np.asarray(time_utc, dtype=object).ravel()
    return any(isinstance(item, np.datetime64) for item in items)


def _julian_day(time_utc: Any) -> FloatArray:
    """Validate UTC datetimes and return their Julian Days (Eq. 4), shaped like the input."""
    if _contains_datetime64(time_utc):
        raise InvalidTimeError(
            "time_utc holds numpy.datetime64 values, which carry no timezone and are not "
            f"accepted; {_TIME_HELP}."
        )
    arr = np.asarray(time_utc, dtype=object)
    shape = arr.shape
    year: list[int] = []
    month: list[int] = []
    day_frac: list[float] = []
    for item in arr.ravel():
        if not isinstance(item, datetime):
            raise InvalidTimeError(
                f"time_utc must hold datetime objects, got {type(item).__name__}; {_TIME_HELP}."
            )
        offset = item.utcoffset()
        if offset is None:
            raise NaiveDatetimeError(
                f"time_utc contains the naive datetime {item!r}; attach UTC explicitly, "
                "e.g. dt.replace(tzinfo=datetime.UTC)."
            )
        if offset != timedelta(0):
            raise NonUtcTimezoneError(
                f"time_utc contains {item!r} with UTC offset {offset}; ORSS does not convert "
                "time zones. Convert to UTC (offset zero) before calling."
            )
        if not _MIN_YEAR <= item.year <= _MAX_YEAR:
            raise YearOutOfRangeError(
                f"year {item.year} is outside the validity of the NREL SPA used here "
                f"({_MIN_YEAR} to {_MAX_YEAR}); use a year in that range."
            )
        seconds = item.hour * 3600 + item.minute * 60 + item.second + item.microsecond * 1.0e-6
        year.append(item.year)
        month.append(item.month)
        day_frac.append(item.day + seconds / 86400.0)
    y = np.asarray(year, dtype=np.float64)
    m = np.asarray(month, dtype=np.float64)
    d = np.asarray(day_frac, dtype=np.float64)
    early = m <= 2  # Eq. 4: January and February count as months 13 and 14 of the previous year.
    y = np.where(early, y - 1.0, y)
    m = np.where(early, m + 12.0, m)
    century = np.floor(y / 100.0)
    gregorian = 2.0 - century + np.floor(century / 4.0)
    jd = np.floor(365.25 * (y + 4716.0)) + np.floor(30.6001 * (m + 1.0)) + d + gregorian - 1524.5
    result: FloatArray = jd.reshape(shape)
    return result


def _holds_bool(value: Any) -> bool:
    if isinstance(value, bool | np.bool_):
        return True
    if isinstance(value, list | tuple):
        return any(_holds_bool(item) for item in value)
    return False


def _as_float(value: ArrayLike, name: str) -> FloatArray:
    """``value`` as a finite float64 array. Booleans, strings, complex numbers, ``None`` and
    anything else that is not a real number are refused (numpy would silently convert some)."""
    if _holds_bool(value):  # numpy would silently turn [True, 0.5] into floats
        raise NonFiniteInputError(
            f"{name} must be a real number or array of them, not booleans "
            "(booleans, strings, complex numbers and None are refused)."
        )
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError) as exc:  # e.g. a ragged nested sequence
        raise NonFiniteInputError(
            f"{name} must be a real number or array of them (not ragged or mixed types)."
        ) from exc
    if raw.dtype.kind == "O":
        real = all(
            isinstance(item, numbers.Real) and not isinstance(item, bool | np.bool_)
            for item in raw.ravel()
        )
    else:
        real = raw.dtype.kind in "iuf"
    if not real:
        raise NonFiniteInputError(
            f"{name} must be a real number or array of them, not {raw.dtype} values "
            "(booleans, strings, complex numbers and None are refused)."
        )
    try:
        arr = raw.astype(np.float64)
    except OverflowError as exc:  # a Python int too large for a float
        raise NonFiniteInputError(f"{name} is too large to be a finite number.") from exc
    if not np.all(np.isfinite(arr)):
        raise NonFiniteInputError(f"{name} must be finite (no NaN or infinity).")
    return arr


@dataclass(frozen=True)
class SolarPosition:
    """Geometric position of the Sun and the Earth-Sun distance.

    Attributes:
        solar_zenith_deg: Zenith angle of the Sun in degrees from the local vertical, geometric
            (no refraction). Above 90 when the Sun is below the horizon.
        solar_azimuth_deg: Azimuth towards the Sun in degrees clockwise from north, in [0, 360).
        earth_sun_distance_au: Earth-Sun distance in astronomical units (Table A4.2 radius
            vector R, Eq. 11 applied to the R terms).

    Each field is a ``float`` for scalar inputs and a ``numpy.ndarray`` of the broadcast shape
    of the inputs otherwise.
    """

    solar_zenith_deg: float | FloatArray
    solar_azimuth_deg: float | FloatArray
    earth_sun_distance_au: float | FloatArray


def _check_delta_t_for_years(delta_t_s: float, julian_day: FloatArray) -> None:
    """Refuse a delta T outside the envelope for the dates (see the module docstring)."""
    if julian_day.size == 0:
        return
    # Year to within a few days, ample for an envelope that changes over centuries.
    year = 2000.0 + (julian_day - 2451545.0) / 365.2425
    centuries = np.abs(year - 1820.0) / 100.0
    nearest = float(np.min(centuries))
    limit = min(MAX_ABS_DELTA_T_S, _DELTA_T_SLACK_S + _DELTA_T_PARABOLA_S * nearest**2)
    if abs(delta_t_s) > limit:
        raise InvalidDeltaTError(
            f"delta_t_s must lie in [-{limit:.0f}, {limit:.0f}] seconds for these dates "
            f"(TT - UT1 is about 69 s in the 2020s; give seconds, not milliseconds), "
            f"got {delta_t_s:g}."
        )


def solar_position(
    time_utc: datetime | Sequence[datetime] | NDArray[np.object_],
    latitude_deg: ArrayLike,
    longitude_deg: ArrayLike,
    height_m: ArrayLike = 0.0,
    *,
    delta_t_s: float = DEFAULT_DELTA_T_S,
) -> SolarPosition:
    """Geometric solar zenith and azimuth and the Earth-Sun distance (NREL SPA).

    Implements Reda and Andreas (2004), NREL/TP-560-34302 (see the module docstring), Eqs. 1-46:
    heliocentric position from the periodic terms of Table A4.2, nutation from Table A4.3,
    apparent right ascension and declination, then the topocentric correction for parallax at
    the observer's latitude and height, and finally the horizontal coordinates
    ``sin(e) = sin(phi) sin(delta') + cos(phi) cos(delta') cos(H')`` (Eq. 41) and
    ``Gamma = atan2(sin H', cos H' sin(phi) - tan(delta') cos(phi))`` (Eq. 45),
    ``azimuth = Gamma + 180`` degrees (Eq. 46), zenith ``= 90 - e`` degrees. No refraction
    correction (Eq. 42) is applied.

    Args:
        time_utc: Timezone-aware ``datetime`` in UTC (offset exactly zero), or a sequence or
            array of them. Treated as UT1 (see the module docstring).
        latitude_deg: Geodetic latitude in degrees, positive north, in [-90, 90].
        longitude_deg: Longitude in degrees, positive east, in [-180, 360].
        height_m: Observer height above the ellipsoid in metres, in
            [:data:`MIN_HEIGHT_M`, :data:`MAX_HEIGHT_M`] = [-500, 100000] (default 0).
        delta_t_s: TT - UT1 in seconds, a single number whose absolute value is at most
            ``min(86400, 7200 + 64 ((year - 1820) / 100)^2)`` (see the module docstring;
            default :data:`DEFAULT_DELTA_T_S`).

    Booleans, strings and other non-numbers are refused for every numeric argument.

    Returns:
        :class:`SolarPosition` with scalar fields for scalar inputs, otherwise arrays of the
        shape obtained by numpy broadcasting ``time_utc`` against the site arguments.

    Raises:
        InvalidTimeError: an element of ``time_utc`` is not a ``datetime`` (this includes
            ``numpy.datetime64``, which carries no timezone).
        NaiveDatetimeError: a datetime has no timezone.
        NonUtcTimezoneError: a datetime has a non-zero UTC offset.
        YearOutOfRangeError: a year outside 1 to 6000.
        NonFiniteInputError: a NaN or infinite site argument or ``delta_t_s``, or one that is
            not a real number (a bool, a string, ...).
        InputShapeError: ``time_utc`` and the site arguments cannot be broadcast together.
        InvalidHeightError: ``height_m`` outside [-500, 100000] m.
        InvalidDeltaTError: ``delta_t_s`` outside the year-dependent envelope (never more than
            86400 s in magnitude).
        InvalidLatitudeError: latitude outside [-90, 90].
        InvalidLongitudeError: longitude outside [-180, 360].

    Validity:
        Years 1 to 6000 (the report claims 0.0003 degrees for -2000 to 6000). Accuracy ignores
        the UT1 - UTC difference (< 0.9 s, < 0.004 degrees in hour angle).
    """
    lat = _as_float(latitude_deg, "latitude_deg")
    lon = _as_float(longitude_deg, "longitude_deg")
    height = _as_float(height_m, "height_m")
    delta_t = _as_float(delta_t_s, "delta_t_s")
    if delta_t.ndim != 0:
        raise NonFiniteInputError("delta_t_s must be a single number of seconds.")
    if abs(float(delta_t)) > MAX_ABS_DELTA_T_S:
        raise InvalidDeltaTError(
            f"delta_t_s must lie in [{-MAX_ABS_DELTA_T_S:g}, {MAX_ABS_DELTA_T_S:g}] seconds "
            f"(TT - UT1; about 69 for the 2020s), got {float(delta_t):g}."
        )
    if np.any((height < MIN_HEIGHT_M) | (height > MAX_HEIGHT_M)):
        raise InvalidHeightError(
            f"height_m must lie in [{MIN_HEIGHT_M:g}, {MAX_HEIGHT_M:g}] metres above the "
            "ellipsoid (the height of an observer, from below the Dead Sea shore to beyond "
            "any airborne sensor)."
        )
    if np.any(np.abs(lat) > 90.0):
        raise InvalidLatitudeError("latitude_deg must lie in [-90, 90] degrees (positive north).")
    if np.any((lon < -180.0) | (lon > 360.0)):
        raise InvalidLongitudeError(
            "longitude_deg must lie in [-180, 360] degrees (positive east)."
        )

    jd = _julian_day(time_utc)
    _check_delta_t_for_years(float(delta_t), jd)
    shape = _broadcast_shape(
        ("time_utc", np.shape(jd)),
        ("latitude_deg", lat.shape),
        ("longitude_deg", lon.shape),
        ("height_m", height.shape),
    )
    jde = jd + float(delta_t) / 86400.0  # Eq. 5
    jce = (jde - 2451545.0) / 36525.0  # Eq. 7
    jme = jce / 10.0  # Eq. 8
    jc = (jd - 2451545.0) / 36525.0  # Eq. 6

    # 3.2: Earth heliocentric longitude (deg), latitude (deg) and radius vector (AU).
    helio_lon_deg = np.degrees(_expand((_L0, _L1, _L2, _L3, _L4, _L5), jme)) % 360.0
    helio_lat_deg = np.degrees(_expand((_B0, _B1), jme))
    radius_au = _expand((_R0, _R1, _R2, _R3, _R4), jme)

    # 3.3: geocentric longitude and latitude.
    theta_deg = (helio_lon_deg + 180.0) % 360.0
    beta_rad = np.radians(-helio_lat_deg)

    # 3.4-3.5: nutation and true obliquity.
    d_psi_deg, d_eps_deg = _nutation_deg(jce)
    u = jme / 10.0
    eps0_arcsec = (
        84381.448
        - 4680.93 * u
        - 1.55 * u**2
        + 1999.25 * u**3
        - 51.38 * u**4
        - 249.67 * u**5
        - 39.05 * u**6
        + 7.12 * u**7
        + 27.87 * u**8
        + 5.79 * u**9
        + 2.45 * u**10
    )  # Eq. 24
    eps_rad = np.radians(eps0_arcsec / 3600.0 + d_eps_deg)  # Eq. 25

    # 3.6-3.7: aberration and apparent sun longitude.
    d_tau_deg = -20.4898 / (3600.0 * radius_au)  # Eq. 26
    lambda_rad = np.radians(theta_deg + d_psi_deg + d_tau_deg)  # Eq. 27

    # 3.8: apparent sidereal time at Greenwich.
    nu0_deg = (
        280.46061837 + 360.98564736629 * (jd - 2451545.0) + 0.000387933 * jc**2 - jc**3 / 38710000.0
    ) % 360.0  # Eq. 28
    nu_deg = nu0_deg + d_psi_deg * np.cos(eps_rad)  # Eq. 29

    # 3.9-3.10: geocentric right ascension and declination.
    alpha_rad = np.arctan2(
        np.sin(lambda_rad) * np.cos(eps_rad) - np.tan(beta_rad) * np.sin(eps_rad),
        np.cos(lambda_rad),
    )  # Eq. 30
    alpha_deg = np.degrees(alpha_rad) % 360.0
    delta_rad = np.arcsin(
        np.sin(beta_rad) * np.cos(eps_rad) + np.cos(beta_rad) * np.sin(eps_rad) * np.sin(lambda_rad)
    )  # Eq. 31

    # 3.11: local hour angle, westward from the meridian.
    hour_deg = (nu_deg + lon - alpha_deg) % 360.0  # Eq. 32
    hour_rad = np.radians(hour_deg)

    # 3.12: topocentric correction for parallax.
    lat_rad = np.radians(lat)
    xi_rad = np.radians(8.794 / (3600.0 * radius_au))  # Eq. 33
    u_rad = np.arctan(0.99664719 * np.tan(lat_rad))  # Eq. 34
    x = np.cos(u_rad) + height / 6378140.0 * np.cos(lat_rad)  # Eq. 35
    y = 0.99664719 * np.sin(u_rad) + height / 6378140.0 * np.sin(lat_rad)  # Eq. 36
    denom = np.cos(delta_rad) - x * np.sin(xi_rad) * np.cos(hour_rad)
    d_alpha_rad = np.arctan2(-x * np.sin(xi_rad) * np.sin(hour_rad), denom)  # Eq. 37
    delta_prime_rad = np.arctan2(
        (np.sin(delta_rad) - y * np.sin(xi_rad)) * np.cos(d_alpha_rad), denom
    )  # Eq. 39
    hour_prime_rad = hour_rad - d_alpha_rad  # Eq. 40

    # 3.14-3.15: topocentric elevation (no refraction), zenith and azimuth.
    sin_e = np.sin(lat_rad) * np.sin(delta_prime_rad) + np.cos(lat_rad) * np.cos(
        delta_prime_rad
    ) * np.cos(hour_prime_rad)
    elevation_deg = np.degrees(np.arcsin(np.clip(sin_e, -1.0, 1.0)))  # Eq. 41
    zenith_deg = 90.0 - elevation_deg  # Eq. 44 with the refraction correction set to zero
    gamma_rad = np.arctan2(
        np.sin(hour_prime_rad),
        np.cos(hour_prime_rad) * np.sin(lat_rad) - np.tan(delta_prime_rad) * np.cos(lat_rad),
    )  # Eq. 45
    # Eq. 46. No wrap guard is needed: gamma is an atan2 result in [-pi, pi], and
    # degrees(-pi) + 180 == 0.0 and degrees(pi) + 180 == 360.0 exactly in IEEE arithmetic, so
    # (degrees + 180) lies in [0, 360] and a modulo of a non-negative number below 720 is exact
    # and below 360. The round-up to 360.0 happens only for a tiny *negative* argument.
    azimuth_deg = (np.degrees(gamma_rad) + 180.0) % 360.0
    zen = np.broadcast_to(zenith_deg, shape)
    azi = np.broadcast_to(azimuth_deg, shape)
    dist = np.broadcast_to(radius_au, shape)
    if shape == ():
        return SolarPosition(float(zen), float(azi), float(dist))
    return SolarPosition(np.array(zen), np.array(azi), np.array(dist))


def _broadcast_shape(*named_shapes: tuple[str, tuple[int, ...]]) -> tuple[int, ...]:
    try:
        return np.broadcast_shapes(*(shape for _, shape in named_shapes))
    except ValueError as exc:
        listing = ", ".join(f"{name} {shape}" for name, shape in named_shapes)
        raise InputShapeError(
            f"the argument shapes cannot be broadcast together: {listing}; make them equal, "
            "or 1 or absent in the dimensions where they differ."
        ) from exc


def direction_vector(zenith_deg: ArrayLike, azimuth_deg: ArrayLike) -> FloatArray:
    """Unit vector (east, north, up) pointing at the given zenith and azimuth.

    Equation: ``(sin z sin a, sin z cos a, cos z)`` with ``z`` the zenith angle from the local
    vertical and ``a`` the azimuth clockwise from north.

    Args:
        zenith_deg: Zenith angle in degrees (0 is straight up, 90 the horizon, 180 straight down).
        azimuth_deg: Azimuth in degrees clockwise from north (any real value; periodic).

    Returns:
        Array of shape ``(..., 3)`` (the broadcast shape of the inputs, then the components
        east, north, up) with unit length.

    Raises:
        NonFiniteInputError: a non-finite angle, or one that is not a real number (booleans and
            strings are refused).
        InputShapeError: the shapes of ``zenith_deg`` and ``azimuth_deg`` cannot be broadcast.
    """
    zen = np.radians(_as_float(zenith_deg, "zenith_deg"))
    azi = np.radians(_as_float(azimuth_deg, "azimuth_deg"))
    _broadcast_shape(("zenith_deg", zen.shape), ("azimuth_deg", azi.shape))
    zen, azi = np.broadcast_arrays(zen, azi)
    horizontal = np.sin(zen)
    result: FloatArray = np.stack(
        [horizontal * np.sin(azi), horizontal * np.cos(azi), np.cos(zen)], axis=-1
    )
    return result


def angles_from_vector(vector: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Zenith and azimuth in degrees of an (east, north, up) vector; inverse of
    :func:`direction_vector`.

    Equation: ``z = atan2(hypot(e, n), u)`` and ``a = atan2(e, n)`` mapped to [0, 360).
    The vector need not have unit length; only its direction is used.
    The components are scaled by a power of two first, so no component size overflows.

    Args:
        vector: Array of shape ``(..., 3)``: east, north, up components in any common unit.

    Returns:
        ``(zenith_deg, azimuth_deg)``, each of shape ``(...)``, zenith in [0, 180] and azimuth
        in [0, 360). At the zenith and nadir (east and north components exactly zero) the azimuth
        is undefined and is returned as 0.0; for horizontal components that are tiny but
        non-zero it is whatever their ratio gives and carries no information.

    Raises:
        NonFiniteInputError: a non-finite component.
        InvalidVectorError: last axis is not of length 3, or a vector has zero length.
    """
    vec = _as_float(vector, "vector")
    if vec.ndim < 1 or vec.shape[-1] != 3:
        raise InvalidVectorError(
            f"vector must have shape (..., 3) as (east, north, up); got shape {vec.shape}."
        )
    east, north, up = vec[..., 0], vec[..., 1], vec[..., 2]
    largest = np.max(np.abs(vec), axis=-1)
    if np.any(largest == 0.0):
        raise InvalidVectorError("vector has zero length, so it has no direction.")
    # Scale by an exact power of two so that hypot cannot overflow for components near the
    # float maximum; only the direction is used, and the scaling changes no bit of the result
    # otherwise.
    at_pole = (east == 0.0) & (north == 0.0)  # signed zeros included
    exponent = np.frexp(largest)[1]
    east, north, up = (np.ldexp(c, -exponent) for c in (east, north, up))
    horizontal = np.hypot(east, north)
    zenith = np.degrees(np.arctan2(horizontal, up))
    azimuth = np.degrees(np.arctan2(east, north)) % 360.0
    # A modulo of a tiny negative angle rounds up to exactly 360.0; the range is [0, 360).
    azimuth = np.where(azimuth >= 360.0, 0.0, azimuth)
    # Azimuth is undefined at the zenith and nadir; documented as 0.0 (atan2 of signed zeros
    # would give 0, 180, ... depending on the signs).
    azimuth = np.where(at_pole, 0.0, azimuth)
    return np.asarray(zenith, dtype=np.float64), np.asarray(azimuth, dtype=np.float64)
