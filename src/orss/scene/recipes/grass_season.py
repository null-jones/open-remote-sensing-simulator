"""How green grass is, by latitude, month and care (docs/science/physics/grass-by-season.md).

A field of grass is in one of three states: ``green`` (a dense growing sward), ``mixed`` (thin,
part dead) or ``dry`` (dormant, cured or burnt). :func:`grass_season` gives the probability of
each for one field, and :func:`field_state` draws the state of one field. The numbers are a
judgment from published descriptions of growing seasons, not a climatology: they were set before
any scene was compared with a picture, and fitted to none.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

import numpy as np

State = Literal["green", "mixed", "dry"]
Care = Literal["sports", "lawn", "verge", "meadow", "pasture"]
STATES: tuple[State, ...] = ("green", "mixed", "dry")
CARES: tuple[Care, ...] = ("sports", "lawn", "verge", "meadow", "pasture")

ANCHORS_DEG: tuple[float, ...] = (0.0, 15.0, 30.0, 45.0, 55.0, 70.0)
"""Latitudes (degrees from the equator) at which the calendar is given; linear between, and the
last holds beyond."""

_GREEN = (
    # equatorial: rain in every month
    (0.85,) * 12,
    # savanna (10 to 20 degrees): rains from May to October, dry season from December to April
    (0.10, 0.10, 0.10, 0.20, 0.45, 0.80, 0.80, 0.80, 0.80, 0.80, 0.50, 0.25),
    # subtropical: mild winter, warm-season grass dormant; a hot summer that browns some
    (0.20, 0.20, 0.40, 0.65, 0.65, 0.55, 0.40, 0.40, 0.45, 0.50, 0.35, 0.20),
    # temperate: spring peak, drought in late summer, cool-season grass part green in winter
    (0.25, 0.25, 0.35, 0.70, 0.85, 0.75, 0.55, 0.45, 0.55, 0.60, 0.45, 0.25),
    # cool temperate
    (0.20, 0.20, 0.30, 0.65, 0.85, 0.80, 0.70, 0.65, 0.70, 0.65, 0.40, 0.20),
    # subarctic: a short growing season; snow is not modelled
    (0.02, 0.02, 0.02, 0.02, 0.30, 0.75, 0.85, 0.75, 0.40, 0.15, 0.02, 0.02),
)
_DRY = (
    (0.03,) * 12,
    (0.65, 0.65, 0.65, 0.50, 0.25, 0.05, 0.05, 0.05, 0.05, 0.05, 0.20, 0.45),
    (0.45, 0.45, 0.25, 0.10, 0.10, 0.20, 0.35, 0.35, 0.30, 0.20, 0.30, 0.45),
    (0.20, 0.20, 0.20, 0.05, 0.02, 0.05, 0.20, 0.30, 0.20, 0.10, 0.15, 0.20),
    (0.20, 0.20, 0.20, 0.08, 0.02, 0.04, 0.10, 0.15, 0.08, 0.07, 0.15, 0.20),
    (0.75, 0.75, 0.75, 0.75, 0.35, 0.05, 0.02, 0.05, 0.20, 0.45, 0.75, 0.75),
)
# (factor on the dry share, factor on the green share); sports turf is watered and fed
_CARE: Mapping[str, tuple[float, float]] = MappingProxyType(
    {
        "lawn": (1.0, 1.0),
        "verge": (1.25, 0.85),
        "meadow": (1.0, 0.9),
        "pasture": (1.0, 0.8),
    }
)
_SPORTS_DRY = 0.3
_SPORTS_GAIN = 0.5  # of the part that is not green


@dataclass(frozen=True)
class GrassSeason:
    """The probability of each state for one field; they add to 1.

    Attributes:
        green, mixed, dry: fraction, 0 to 1.
    """

    green: float
    mixed: float
    dry: float

    def of(self, state: State) -> float:
        return {"green": self.green, "mixed": self.mixed, "dry": self.dry}[state]

    def spread(self, state: State) -> float:
        """The standard deviation, between fields, of being in ``state`` (0 to 0.5): the spread
        of a field's state about the share."""
        p = self.of(state)
        return float(np.sqrt(p * (1.0 - p)))


def northern_month(latitude_deg: float, month: int) -> int:
    """The month of the northern calendar with the same season as ``month`` at this latitude:
    six months later south of the equator."""
    _check(latitude_deg, month)
    return month if latitude_deg >= 0 else (month + 5) % 12 + 1


def _check(latitude_deg: float, month: int) -> None:
    if not -90 <= latitude_deg <= 90:
        raise ValueError(f"latitude_deg must be from -90 to 90, got {latitude_deg!r}")
    if type(month) is not int or not 1 <= month <= 12:
        raise ValueError(f"month must be a whole number from 1 to 12, got {month!r}")


def grass_season(latitude_deg: float, month: int, care: Care = "lawn") -> GrassSeason:
    """The probability that a field of grass is green, mixed or dry.

    Args:
        latitude_deg: degrees, -90 to 90; south of the equator the calendar is six months on.
        month: 1 to 12.
        care: ``sports`` (watered turf), ``lawn`` (mown), ``verge`` (mown rarely, poor soil),
            ``meadow`` (cut for hay) or ``pasture`` (grazed).

    Returns:
        :class:`GrassSeason`, shares of 0 or more adding to 1.

    Validity: a typical year, unwatered except sports turf, at low ground; latitude stands for
    climate, so a wet coast and a dry interior at one latitude read the same, and snow is not
    modelled. Sources: docs/science/physics/grass-by-season.md.

    Raises:
        ValueError: a latitude, month or care out of range.
    """
    m = northern_month(latitude_deg, month) - 1
    if care not in CARES:
        raise ValueError(f"care must be one of {', '.join(CARES)}, got {care!r}")
    lat = min(abs(latitude_deg), ANCHORS_DEG[-1])
    green = float(np.interp(lat, ANCHORS_DEG, [row[m] for row in _GREEN]))
    dry = float(np.interp(lat, ANCHORS_DEG, [row[m] for row in _DRY]))
    if care == "sports":
        green, dry = green + _SPORTS_GAIN * (1.0 - green), dry * _SPORTS_DRY
    else:
        dry_factor, green_factor = _CARE[care]
        green, dry = green * green_factor, dry * dry_factor
    dry = min(dry, 1.0 - green)
    return GrassSeason(green, 1.0 - green - dry, dry)


def field_state(season: GrassSeason, draw: float) -> State:
    """The state of one field for a uniform ``draw`` from 0 to 1."""
    if draw < season.green:
        return "green"
    return "mixed" if draw < season.green + season.mixed else "dry"
