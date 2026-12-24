"""The optional ``water`` block of a scene document (ADR-0009, section 5; WP-8.3).

Only what the renderer does today is in: level clear water (pure water, which absorbs and
scatters), over a bottom of level zones whose rest may slope, with upright walls at the outline
and the steps. Everything else that ADR-0009 names (turbidity and other particles, algae, waves,
scum, tides, gridded depths, datums) is refused by name, never ignored.

Water is level. Depths are metres below :attr:`WaterBody.level_m`; where there is an outline
that level is the ground, z = 0, and outside the outline there is ordinary ground.
"""

import math
from collections.abc import Mapping
from typing import Annotated, Any, Literal, Self

from pydantic import Discriminator, Field, Tag, model_validator

from orss.scene.spec.surfaces import MAX_AREAS, MAX_MASK_CORNERS, AreaShape
from orss.specs.base import (
    FiniteFloat,
    Id,
    Problem,
    SpecModel,
    raise_problems,
)
from orss.specs.codes import IssueCode
from orss.specs.hashing import NEW_FIELD, Added

__all__ = [
    "LOWEST_WAVELENGTH_NM",
    "MAX_BOTTOM_ZONES",
    "MAX_DEPTH_M",
    "MAX_SLOPE_DEG",
    "WATER_PRESETS",
    "BottomZoneSpec",
    "ConstantDepth",
    "SlopeDepth",
    "WaterBody",
    "WaterBottom",
    "WaterOutline",
]

WATER_PRESETS = ("pure_water",)
"""The presets that work today."""
PLANNED_PRESETS = ("clear_coast", "clear_lake", "coastal", "turbid_river", "bloom_lake")
MAX_BOTTOM_ZONES = 64
"""Most bottom zones of one water body."""
MAX_DEPTH_M = 10_000.0
MAX_SLOPE_DEG = 45.0
"""Steepest sloping bottom; steeper is a wall."""
LOWEST_WAVELENGTH_NM = 350.0
"""Shortest wavelength the water's optics are known at."""
_NOT_YET = "not there yet (water is level and clear, ADR-0009). Remove it"
_NOT_YET_FIELDS = {
    "waves": "waves and wind",
    "scum": "surface scum",
    "content": "turbidity, sediment, algae and dissolved matter",
    "turbidity": "turbidity",
    "secchi_m": "turbidity",
    "salinity": "salt water",
    "tide_m": "tides (give level_m)",
    "datum": "vertical datums",
    "datum_offset_m": "vertical datums",
    "optics": "custom absorption and scattering",
}


def _not_yet(data: object, names: Mapping[str, str], where: tuple[str, ...] = ()) -> None:
    if not isinstance(data, Mapping):
        return
    raise_problems(
        [
            Problem((*where, key), IssueCode.NOT_YET_SUPPORTED, f"{names[key]}: {_NOT_YET}")
            for key in data
            if key in names
        ]
    )


def _corners(areas: tuple[AreaShape, ...]) -> int:
    return sum(len(a.outer_m) + sum(len(h) for h in a.holes_m) for a in areas)


class ConstantDepth(SpecModel):
    """One depth over the whole water body (where no zone says otherwise)."""

    type: Literal["constant"] = Field(default="constant", description="Selects this depth.")
    depth_m: Annotated[
        FiniteFloat,
        Field(
            gt=0,
            le=MAX_DEPTH_M,
            description="Depth of the bottom below the water level, m, above 0. A place with "
            "no water is ground: leave it out of the water's outline.",
        ),
    ]

    @model_validator(mode="before")
    @classmethod
    def _later_kinds(cls, data: Any) -> Any:
        if isinstance(data, Mapping) and data.get("type") == "grid":
            raise_problems(
                [
                    Problem(
                        ("type",),
                        IssueCode.NOT_YET_SUPPORTED,
                        "'grid' depths: not there yet. Use a number (or "
                        "{type: constant, depth_m: ...}), {type: slope, ...} and bottom.zones "
                        "for level steps",
                        data["type"],
                    )
                ]
            )
        return data


class SlopeDepth(SpecModel):
    """A sloping bottom: a plane, given by its depth at one place, its slope and its direction.
    It needs an outline, inside which it may not rise above the water. Zones are level."""

    type: Literal["slope"] = Field(description="Selects this depth.")
    depth_m: Annotated[
        FiniteFloat,
        Field(gt=0, le=MAX_DEPTH_M, description="Depth below the water level at at_m, m."),
    ]
    at_m: tuple[FiniteFloat, FiniteFloat] = Field(
        description="The place (metres east and north) where the depth is depth_m."
    )
    slope_deg: Annotated[
        FiniteFloat,
        Field(
            ge=0,
            le=MAX_SLOPE_DEG,
            description="Angle of the bottom against the level, degrees; 0 is the same as a "
            "constant depth.",
        ),
    ]
    down_toward_deg: Annotated[
        FiniteFloat,
        Field(
            ge=0,
            le=360,
            description="Compass direction, degrees clockwise from north, in which the bottom "
            "gets deeper (0 north, 90 east).",
        ),
    ]


def _depth_kind(value: Any) -> str:
    kind = (
        value.get("type", "constant")
        if isinstance(value, Mapping)
        else getattr(value, "type", "constant")
    )
    # what is not a kind of its own is told by ConstantDepth
    return kind if kind == "slope" else "constant"


Depth = Annotated[
    Annotated[ConstantDepth, Tag("constant")] | Annotated[SlopeDepth, Tag("slope")],
    Discriminator(_depth_kind),
]


def _depth_schema(schema: dict[str, Any]) -> None:
    """Publish the number shorthand beside the depth objects."""
    union = {k: schema.pop(k) for k in ("oneOf", "anyOf", "discriminator") if k in schema}
    objects = union.get("oneOf") or union.get("anyOf") or []
    schema["anyOf"] = [{"type": "number", "exclusiveMinimum": 0, "maximum": MAX_DEPTH_M}, *objects]


class BottomZoneSpec(SpecModel):
    """A level part of the bottom; over a level rest, a step shallower than it."""

    depth_m: Annotated[
        FiniteFloat,
        Field(
            gt=0,
            le=MAX_DEPTH_M,
            description="Depth of this part below the water level, m, above 0, and, where "
            "bottom.depth is constant, not more than it. A place with no water is ground: "
            "leave it out of the outline.",
        ),
    ]
    material: Id | None = Field(
        default=None,
        description="Material of the bottom here (an id of materials, plain or layered); "
        "default: that of bottom.material.",
    )
    areas: tuple[AreaShape, ...] = Field(
        min_length=1,
        max_length=MAX_AREAS,
        description="Where this step is, seen from above (metres east and north). Zones may "
        "touch but not overlap. An upright wall stands between parts of different depth.",
    )


class WaterBottom(SpecModel):
    """The bottom: a level or sloping rest, and level zones in it."""

    depth: Depth = Field(
        description="The rest of the bottom, which is everywhere no zone is: metres, or "
        "{type: constant, depth_m: ...}, or {type: slope, ...}. A constant one is the deepest "
        "part.",
        json_schema_extra=_depth_schema,
    )
    material: Id | None = Field(
        default=None,
        description="Material of the bottom (an id of materials, plain or layered, matt); "
        "default: the ground's.",
    )
    zones: tuple[BottomZoneSpec, ...] = Field(
        default=(),
        max_length=MAX_BOTTOM_ZONES,
        description="Level parts; over a constant depth, each shallower than it.",
    )
    wall_material: Annotated[Id | None, Added(NEW_FIELD, neutral=None)] = Field(
        default=None,
        description="Material of every upright wall, at the outline and at the steps (matt); "
        "default: each wall has the bottom material of the shallower part beside it (at the "
        "outline, of the part it borders).",
    )

    @model_validator(mode="before")
    @classmethod
    def _shorthand(cls, data: Any) -> Any:
        if isinstance(data, Mapping):
            depth = data.get("depth")
            if isinstance(depth, int | float) and not isinstance(depth, bool):
                data = {**data, "depth": {"type": "constant", "depth_m": depth}}
        return data

    @model_validator(mode="after")
    def _steps(self) -> Self:
        problems = [
            Problem(
                ("zones", i, "depth_m"),
                IssueCode.INVALID_RANGE,
                f"is deeper than the rest of the bottom ({self.depth.depth_m:g} m), which must "
                "be the deepest: make bottom.depth at least as deep, or this zone shallower",
                zone.depth_m,
            )
            for i, zone in enumerate(self.zones)
            if zone.depth_m > self.depth.depth_m and self.depth.type == "constant"
        ]
        if sum(_corners(z.areas) for z in self.zones) > MAX_MASK_CORNERS:
            problems.append(
                Problem(
                    ("zones",),
                    IssueCode.TOO_MANY,
                    f"the zones have too many corners; at most {MAX_MASK_CORNERS} together: "
                    "simplify the outlines",
                )
            )
        raise_problems(problems)
        return self


class WaterOutline(SpecModel):
    """Where the water is, seen from above; without it, everywhere."""

    areas: tuple[AreaShape, ...] = Field(
        min_length=1,
        max_length=MAX_AREAS,
        description="Outlines of the water (metres east and north), which may overlap. Holes "
        "are islands.",
    )

    @model_validator(mode="after")
    def _size(self) -> Self:
        if _corners(self.areas) > MAX_MASK_CORNERS:
            raise_problems(
                [
                    Problem(
                        ("areas",),
                        IssueCode.TOO_MANY,
                        f"the outline has too many corners; at most {MAX_MASK_CORNERS}: "
                        "simplify it",
                    )
                ]
            )
        return self


class WaterBody(SpecModel):
    """A level body of clear water (ADR-0009). It absorbs light and scatters it a little, as
    pure water does: no particles or waves."""

    preset: Literal["pure_water"] = Field(
        default="pure_water",
        description="Which water. 'pure_water': the optics of real, pure fresh water at 25 degC. "
        "It absorbs light and scatters it as pure water does; turbidity and algae are not there "
        "yet. Below 700 nm its absorption is still "
        "illustrative, not measured.",
    )
    outline: WaterOutline | None = Field(
        default=None,
        description="Where the water is; without it, everywhere (the ground plane is then all "
        "water surface).",
    )
    level_m: Annotated[
        FiniteFloat,
        Field(
            ge=-10_000,
            le=10_000,
            description="Height of the water surface, m. With an outline it must be 0, the "
            "ground beside the water.",
        ),
    ] = 0.0
    bottom: WaterBottom = Field(description="Depth and material of the bottom.")

    def rest_depths_m(self) -> tuple[float, float]:
        """The shallowest and the deepest of the rest of the bottom, m: the same unless it
        slopes, then those at the outline's corners."""
        depth = self.bottom.depth
        if depth.type != "slope" or depth.slope_deg == 0 or self.outline is None:
            return depth.depth_m, depth.depth_m
        azimuth = math.radians(depth.down_toward_deg)
        rise = math.tan(math.radians(depth.slope_deg))
        found = [
            depth.depth_m
            + rise
            * ((x - depth.at_m[0]) * math.sin(azimuth) + (y - depth.at_m[1]) * math.cos(azimuth))
            for area in self.outline.areas
            for x, y in area.outer_m
        ]
        return max(min(found), 0.0), max(found)

    @model_validator(mode="before")
    @classmethod
    def _later_parts(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        preset = data.get("preset")
        if preset in PLANNED_PRESETS:
            raise_problems(
                [
                    Problem(
                        ("preset",),
                        IssueCode.NOT_YET_SUPPORTED,
                        f"the preset '{preset}' is water with particles or algae, which is "
                        "not there yet (only pure water so far): use 'pure_water'",
                        preset,
                    )
                ]
            )
        _not_yet(data, _NOT_YET_FIELDS)
        return data

    @model_validator(mode="after")
    def _level(self) -> Self:
        if self.outline is not None and self.level_m != 0:
            raise_problems(
                [
                    Problem(
                        ("level_m",),
                        IssueCode.CONFLICTING_FIELDS,
                        "must be 0 with an outline, the level of the ground beside the water "
                        "(walls above the water are not modelled): remove level_m",
                        self.level_m,
                    )
                ]
            )
        return self
