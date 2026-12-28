"""Grass of a map: each mapped area its own draw of a green, mixed or dry sward (WP-2.10o).

The shares of the states come from :mod:`orss.scene.recipes.grass_season` for the latitude,
the season and the care the tags suggest. All areas of one category are painted by one ramp of
measured field spectra (docs/science/physics/grass-by-season.md); a field takes the part of the
ramp of its state, so two fields differ while one field varies as before. Mixes that are no
single field (gardens, yards, rough ground) take the spectra of the likeliest state for the place
and month.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from orss.osm.features import Source
from orss.scene.recipes._common import stream
from orss.scene.recipes.grass_season import (
    STATES,
    Care,
    GrassSeason,
    State,
    field_state,
    grass_season,
)

Season = Literal["auto", "spring", "summer", "late_summer", "autumn", "winter"]
Grass = Literal["auto", "green", "mixed", "dry"]

_MONTHS = {"spring": 4, "summer": 6, "late_summer": 8, "autumn": 10, "winter": 1}
"""The month of each season north of the equator; six months on south of it."""
_NAMES = ("January", "February", "March", "April", "May", "June",
          "July", "August", "September", "October", "November", "December")  # fmt: skip

_USGS = "usgs_splib07:splib07a_Grass_"


def _field(name: str) -> str:
    return f"ecosis:{name}"


# The stops of the ramp, from the greenest to bare soil: name, mean share over the whole ramp, and
# the spectra of the starter pack of which the seed picks one. The dense swards are field spectra
# of NDVI 0.75 to 0.85, the thin ones 0.54 to 0.57.
STOPS: tuple[tuple[str, float, tuple[str, ...]], ...] = (
    ("grass_lush", 0.22, (_field("5b9931c0a78fc802388fd41a"), _field("5b9931c0a78fc802388fd418"),
                          _field("5b9931c0a78fc802388fd41b"))),  # dense, vivid
    ("grass_herb", 0.22, (_field("5b9931dba78fc802388fd69d"), _field("5b9931c9a78fc802388fd4f3"),
                          _field("5b9931dba78fc802388fd699"))),  # dense, another species
    ("grass_thin", 0.16, (_field("5b9931c9a78fc802388fd4f2"),)),
    ("turf_pale", 0.10, (_field("5b9931cda78fc802388fd556"),)),
    ("grass_dry", 0.12, (f"{_USGS}Golden_Dry_GDS480_ASDFRa_AREF",)),
    ("thatch", 0.09, (f"{_USGS}CA01-TACA-1_meadow_NPV_ASDFRa_AREF",)),
    ("straw", 0.05, (f"{_USGS}AETR70_CA01-AETR-2_NPV_ASDFRa_AREF",)),
    ("dirt", 0.04, ("ecostress:soil.mollisol.argiustoll.none.all.90p128s.jhu.becknic",)),
)  # fmt: skip

# the part of the ramp a field of each state uses (the green part holds the dense swards, with a
# little thin; the dry part the dry swards and soil), and, by care, how far it is shifted
PARTS: dict[State, tuple[float, float]] = {
    "green": (0.0, 0.47),
    "mixed": (0.30, 0.76),
    "dry": (0.68, 1.0),
}
_SHIFT: dict[Care, float] = {
    "sports": -0.10,
    "lawn": 0.0,
    "verge": 0.08,
    "meadow": 0.06,
    "pasture": 0.06,
}
JITTER = 0.05
"""A field's part is moved by up to this, so that fields of one state differ too."""

SCALES_M = [9.0, 2.5, 0.7, 0.22]
MIX = 0.1
BRIGHTNESS = {"cv": 0.05, "scales_m": [0.7, 0.25, 0.08]}
"""The sizes and the mottle that mapped grass had before (a lawn and pasture mix)."""


def month_of(season: Season, latitude_deg: float) -> int:
    """The month meant by ``season`` at a latitude; ``auto`` is early summer."""
    north = _MONTHS["summer" if season == "auto" else season]
    return north if latitude_deg >= 0 else (north + 5) % 12 + 1


def care_of(source: Source) -> Care:
    """How a mapped area of grass is kept, from its tags."""
    tags = source.tags
    if tags.get("leisure") == "pitch" or tags.get("leisure") == "golf_course":
        return "sports"
    if tags.get("meadow") == "pasture":
        return "pasture"
    if tags.get("landuse") == "meadow" or tags.get("natural") == "grassland":
        return "meadow"
    if tags.get("highway") or tags.get("area:highway"):
        return "verge"
    return "lawn"


@dataclass
class Swards:
    """The grass of one scene, and a count of the states its fields drew."""

    seed: int
    latitude_deg: float
    season: Season
    grass: Grass
    drawn: dict[State, int] = field(default_factory=lambda: dict.fromkeys(STATES, 0))

    @property
    def month(self) -> int:
        return month_of(self.season, self.latitude_deg)

    def season_of(self, care: Care) -> GrassSeason:
        return grass_season(self.latitude_deg, self.month, care)

    def state(self, name: str, care: Care) -> State:
        """The state of one patch of ground called ``name``."""
        if self.grass != "auto":
            return self.grass
        draw = float(stream(self.seed, f"grass state {name}").random())
        return field_state(self.season_of(care), draw)

    def part(self, source: Source, number: int) -> tuple[float, float]:
        """``(from, to)`` on the ramp of polygon ``number`` of the element."""
        care = care_of(source)
        name = f"{source.kind} {source.id} {number}"
        state = self.state(name, care)
        self.drawn[state] += 1
        start, stop = PARTS[state]
        move = _SHIFT[care] + float(stream(self.seed, f"grass move {name}").uniform(-1, 1)) * JITTER
        # reflected at the ramp's ends, so that no two fields are held at one place there
        if move < -start:
            move = -2.0 * start - move
        elif move > 1.0 - stop:
            move = 2.0 * (1.0 - stop) - move
        return round(start + move, 4), round(stop + move, 4)

    def spectra(self) -> dict[str, str]:
        """The spectrum of each stop of the ramp."""
        picks = stream(self.seed, "grass spectra").random(len(STOPS))
        return {
            name: ids[min(int(draw * len(ids)), len(ids) - 1)]
            for (name, _, ids), draw in zip(STOPS, picks, strict=True)
        }

    def patch_spectrum(self, care: Care) -> str:
        """The spectrum of a whole scene's grass of one care where it is no field of its own:
        of the likeliest state, because one draw would turn every garden of a scene at once."""
        role: dict[State, str] = {"green": "grass_lush", "mixed": "grass_thin", "dry": "grass_dry"}
        state: State = self.grass if self.grass != "auto" else self.likeliest(care)
        return self.spectra()[role[state]]

    def likeliest(self, care: Care) -> State:
        """The state with the largest share for the place and month."""
        return max(STATES, key=self.season_of(care).of)

    def stops(self, names: Sequence[str]) -> list[dict[str, Any]]:
        """The ramp's stops, over the materials ``names`` (those of :data:`STOPS`)."""
        stops: list[dict[str, Any]] = []
        for name, (role, share, _) in zip(names, STOPS, strict=True):
            stop: dict[str, Any] = {"material": name, "share": share}
            if role == "dirt":
                stop["semantic_class"] = "soil"
            stops.append(stop)
        return stops

    def note(self) -> str | None:
        """What was assumed, for the scene; ``None`` with no mapped grass."""
        total = sum(self.drawn.values())
        month = f"{_NAMES[self.month - 1]} at {abs(self.latitude_deg):.0f} degrees "
        month += "north" if self.latitude_deg >= 0 else "south"
        if self.grass != "auto":
            return f"all grass is assumed {self.grass}, as asked (option grass)"
        if not total:
            return None
        counts = ", ".join(f"{self.drawn[s]} {s}" for s in STATES if self.drawn[s])
        areas = "area" if total == 1 else "areas"
        return (
            f"grass is assumed as in {month}: {total} mapped {areas}, {counts}; "
            "change it with the options season and grass"
        )
