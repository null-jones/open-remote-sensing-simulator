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

Climate = Literal["forest", "grassland", "desert"]
Grass = Literal["auto", "green", "mixed", "dry"]
CLIMATE_SCALE: dict[Climate, float] = {"forest": 1.0, "grassland": 0.8, "desert": 0.5}
"""Of what a temperate forest climate has green, what these have (chosen): towns' vegetation
(greenery) and fields of grass alike."""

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

# A field is a short stretch of the ramp: where its middle may lie, by state (the green fields
# among the dense swards, the dry ones among the dead grass and soil) ...
CENTRES: dict[State, tuple[float, float]] = {
    "green": (0.08, 0.32),
    "mixed": (0.42, 0.64),
    "dry": (0.78, 0.90),
}
# ... how far care moves it ...
_SHIFT: dict[Care, float] = {
    "sports": -0.04,
    "lawn": 0.0,
    "verge": 0.04,
    "meadow": 0.03,
    "pasture": 0.03,
}
# ... and how long it is: what is mown often is more even than what is not. Assumed.
WIDTHS: dict[Care, float] = {
    "sports": 0.06,
    "lawn": 0.10,
    "verge": 0.16,
    "pasture": 0.20,
    "meadow": 0.24,
}
DRY_WIDER = 1.5
"""Dead grass, thatch and bare soil lie side by side in a dry sward, so it is less even."""

SCALES_M = [48.0, 16.0, 5.0, 1.6, 0.5]
"""Drift over tens of metres, patches of metres and tufts below one (each scale's share of the
variation goes with its size, ``orss.scene.surface.noise``)."""
MIX = 0.25
"""Wide enough that one stop passes into the next without an edge."""
WARP = {"amplitude_m": 3.0, "scale_m": 11.0}
"""Bends the patches, so that they are not of one shape."""
BRIGHTNESS = {"cv": 0.04, "scales_m": [1.6, 0.5, 0.15]}
"""Light and shade of tufts."""


def month_of(month: int | None, latitude_deg: float) -> int:
    """``month``; unset, early summer: June north of the equator, December south of it."""
    return month if month is not None else (6 if latitude_deg >= 0 else 12)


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
    given_month: int | None
    climate: Climate
    grass: Grass
    drawn: dict[State, int] = field(default_factory=lambda: dict.fromkeys(STATES, 0))

    @property
    def month(self) -> int:
        return month_of(self.given_month, self.latitude_deg)

    def season_of(self, care: Care) -> GrassSeason:
        found = grass_season(self.latitude_deg, self.month, care)
        if care == "sports":  # watered
            return found
        # the factor that thins the trees of the climate also thins the green fields; what they
        # lose is dry
        green = found.green * CLIMATE_SCALE[self.climate]
        return GrassSeason(green, found.mixed, found.dry + found.green - green)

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
        low, high = CENTRES[state]
        middle = float(stream(self.seed, f"grass move {name}").uniform(low, high)) + _SHIFT[care]
        width = WIDTHS[care] * (DRY_WIDER if state == "dry" else 1.0)
        start = min(max(middle - width / 2, 0.0), 1.0 - width)
        return round(start, 4), round(start + width, 4)

    def spectra(self) -> dict[str, str]:
        """The spectrum of each stop of the ramp."""
        picks = stream(self.seed, "grass spectra").random(len(STOPS))
        return {
            name: ids[min(int(draw * len(ids)), len(ids) - 1)]
            for (name, _, ids), draw in zip(STOPS, picks, strict=True)
        }

    def patch_spectrum(self, care: Care) -> str:
        """The spectrum of a whole scene's grass of one care where it is no field of its own:
        of the likeliest state, because one draw would turn every garden of a scene at once.
        These patches lie beside soil and paving, so a green one is a thin sward: a dense one
        would stand out in blobs."""
        role: dict[State, str] = {"green": "grass_thin", "mixed": "turf_pale", "dry": "grass_dry"}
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
            "change it with the options month, climate and grass"
        )
